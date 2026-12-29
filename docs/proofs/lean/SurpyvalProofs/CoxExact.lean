import SurpyvalProofs.CoxEvents
import SurpyvalProofs.CoxExactBend

/-!
# The terms of the partial likelihood: exact ties

`docs/proofs/cox.rst`, Theorem 1 and Lemma E for exact ties. `comesFirst` is the chance that all deaths come before all
survivors: the first survivor leaves at the age `t`, and all deaths have failed by then. `comesFirst_is_chance` says that it is that chance
for independent exponential lives.
-/

open Real Set Filter Topology MeasureTheory
open Surpyval.CoxHill Surpyval.CoxLogSum Surpyval.CoxEvents Surpyval.CoxExactBend

namespace Surpyval.CoxExact

variable {ι : Type*}

/-- The chance that all of `D` come before all of `S`, for independent exponential lives with the rates `r`. -/
noncomputable def comesFirst (D S : Finset ι) (r : ι → ℝ) : ℝ :=
  ∫ t in Ioi (0 : ℝ), (∑ i ∈ S, r i) * exp (-((∑ i ∈ S, r i) * t)) * ∏ j ∈ D, (1 - exp (-(r j * t)))

/-- It is the chance of `CoxExactBend.lean`, for the logs of the rates over that of the survivors together. -/
lemma comesFirst_eq {D S : Finset ι} {r : ι → ℝ} (hr : ∀ i, 0 < r i) (hS : S.Nonempty) :
    comesFirst D S r = chance D fun j => log (r j) - log (∑ i ∈ S, r i) := by
  set L := ∑ i ∈ S, r i with hL
  have hL0 : 0 < L := Finset.sum_pos (fun i _ => hr i) hS
  have himg : (fun w : ℝ => exp w / L) '' univ = Ioi 0 := by
    ext t
    simp only [image_univ, mem_range, mem_Ioi]
    constructor
    · rintro ⟨w, rfl⟩; positivity
    · intro ht; exact ⟨log (t * L), by rw [exp_log (by positivity)]; field_simp⟩
  have hd : ∀ w ∈ (univ : Set ℝ), HasDerivWithinAt (fun w : ℝ => exp w / L) (exp w / L) univ w := fun w _ =>
    ((hasDerivAt_exp w).div_const L).hasDerivWithinAt
  have hinj : InjOn (fun w : ℝ => exp w / L) univ := fun a _ b _ h => by
    have : exp a = exp b := by simpa [hL0.ne'] using h
    exact exp_injective this
  rw [comesFirst, ← himg, integral_image_eq_integral_abs_deriv_smul MeasurableSet.univ hd hinj, setIntegral_univ, chance]
  congr 1; funext w
  rw [dens_eq, abs_of_pos (by positivity), smul_eq_mul]
  have h1 : L * (exp w / L) = exp w := by field_simp
  have h2 : ∀ j, r j * (exp w / L) = exp (w + (log (r j) - log L)) := fun j => by
    rw [exp_add, exp_sub, exp_log (hr j), exp_log hL0]; ring
  simp only [← hL, h1, h2]
  rw [sub_eq_add_neg w, exp_add]; field_simp

section terms
variable [DecidableEq ι] {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (φ : ι → E →L[ℝ] ℝ) (e : Event ι)

/-- The term of an event with exact ties: the log of the chance that the deaths come before the survivors; 0 without a survivor. -/
noncomputable def exactTies (y : E) : ℝ := if e.S = ∅ then 0 else log (comesFirst e.D e.S fun i => exp (φ i y))

variable {φ e}

/-- the log of the rate of a death over that of the survivors together -/
noncomputable def ahead (φ : ι → E →L[ℝ] ℝ) (e : Event ι) (y : E) (j : ι) : ℝ := φ j y - logSum (fun _ => 1) e.S fun i => φ i y

lemma exact_eq (hS : e.S ≠ ∅) (y : E) : exactTies φ e y = log (chance e.D (ahead φ e y)) := by
  rw [exactTies, ite_eq_right hS, comesFirst_eq (fun i => exp_pos _) (Finset.nonempty_of_ne_empty hS)]
  congr 2; funext j
  simp [ahead, logSum]

/-- the way of `ahead` along a line -/
lemma ahead_way (hS : e.S.Nonempty) (y d : E) :
    Way e.D (fun s => ahead φ e (y + s • d))
      (fun s j => φ j d - mean (fun _ => 1) e.S (fun i => φ i y + s * φ i d) fun i => φ i d)
      (fun s _ => -var (fun _ => 1) e.S (fun i => φ i y + s * φ i d) fun i => φ i d) := by
  have h1 : ∀ i ∈ e.S, (0 : ℝ) < (fun _ : ι => (1 : ℝ)) i := fun _ _ => one_pos
  refine ⟨fun j _ s => ?_, fun j _ s => ?_, fun j _ => ?_⟩
  · have h2 : (fun s : ℝ => ahead φ e (y + s • d) j) = fun s => (φ j y + s * φ j d) -
        logSum (fun _ => 1) e.S fun i => φ i y + s * φ i d := by
      funext s; rw [ahead, line_arg]; simp
    rw [h2]
    have h3 : HasDerivAt (fun s : ℝ => φ j y + s * φ j d) (φ j d) s :=
      (((hasDerivAt_id s).mul_const (φ j d)).const_add _).congr_deriv (by ring)
    exact h3.sub (logSum_deriv hS h1 _ _ s)
  · exact (logSum_deriv2 hS h1 (fun i => φ i y) (fun i => φ i d) s).const_sub _
  · exact (continuous_iff_continuousAt.mpr fun s =>
      (logSum_deriv3 hS h1 (fun i => φ i y) (fun i => φ i d) s).continuousAt).neg

lemma ahead_cont (hS : e.S.Nonempty) (j : ι) : Continuous fun y => ahead φ e y j := by
  refine (φ j).continuous.sub (Continuous.log (continuous_finsetSum _ fun i _ =>
    continuous_const.mul (continuous_exp.comp (φ i).continuous)) fun y => ?_)
  exact (Finset.sum_pos (fun i _ => by positivity) hS).ne'

/-- **Theorem 1** and **Lemma E** of cox.rst for exact ties. -/
theorem exact_is_term : Term (exactTies φ e) (levelK φ e) (neverK φ e) := by
  by_cases hS0 : e.S = ∅
  · -- without a survivor the term is 0
    have h0 : exactTies φ e = fun _ => 0 := by funext y; rw [exactTies, ite_eq_left hS0]
    have hlev : ∀ d, d ∈ levelK φ e := fun d => (mem_levelK φ e).mpr (Or.inl hS0)
    have hnev : ∀ d, d ∈ neverK φ e := fun d i _ j hj => by rw [hS0] at hj; simp at hj
    rw [h0]
    exact ⟨continuous_const, fun _ _ _ => rfl, fun d hd => absurd (hlev d) hd, fun d _ => hnev d,
      fun _ _ _ _ _ _ => le_rfl, fun d hd => absurd (hnev d) hd, ⟨0, fun _ => le_rfl⟩⟩
  have hS : e.S.Nonempty := Finset.nonempty_of_ne_empty hS0
  have h1 : ∀ i ∈ e.S, (0 : ℝ) < (fun _ : ι => (1 : ℝ)) i := fun _ _ => one_pos
  have hf : exactTies φ e = fun y => log (chance e.D (ahead φ e y)) := funext fun y => exact_eq hS0 y
  have hline : ∀ (y d : E) (s : ℝ) (j : ι), ahead φ e (y + s • d) j =
      φ j y + s * φ j d - logSum (fun _ => 1) e.S fun i => φ i y + s * φ i d := fun y d s j => by
    rw [ahead, line_arg]; simp
  rw [hf]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ⟨0, fun y => log_nonpos (chance_pos _).le (chance_le_one _)⟩⟩
  · -- continuous
    refine Continuous.log ?_ fun y => (chance_pos _).ne'
    refine continuous_of_dominated (F := fun y w => exp (-U e.D (ahead φ e y) w)) (bound := fun w => exp (w - exp w))
      (fun y => (dens_int _).aestronglyMeasurable) (fun y => Eventually.of_forall fun w => ?_) base_int
      (Eventually.of_forall fun w => ?_)
    · rw [norm_of_nonneg (exp_pos _).le]; exact dens_le _ w
    · refine continuous_exp.comp (Continuous.neg ?_)
      exact continuous_const.sub (continuous_finsetSum _ fun j _ =>
        hlog_cont.comp (continuous_const.add (ahead_cont hS j)))
  · -- along a level direction nothing moves
    intro d hd y
    have hd := ((mem_levelK φ e).mp hd).resolve_left hS0
    obtain ⟨i0, hi0⟩ := hS
    have h2 : ∀ j ∈ e.D, ahead φ e (y + d) j = ahead φ e y j := fun j hj => by
      rw [ahead, ahead]
      have h3 : logSum (fun _ => 1) e.S (fun i => φ i (y + d)) = logSum (fun _ => 1) e.S (fun i => φ i y) + φ j d := by
        simp only [map_add]
        exact logSum_const ⟨i0, hi0⟩ h1 _ fun i hi => hd i (e.S_sub hi) j (e.D_sub hj)
      rw [h3, map_add]; ring
    have h4 : chance e.D (ahead φ e (y + d)) = chance e.D (ahead φ e y) :=
      le_antisymm (chance_mono fun j hj => (h2 j hj).le) (chance_mono fun j hj => (h2 j hj).ge)
    simp only [h4]
  · -- along any other the log bends down
    intro d hd y
    obtain ⟨g1, g2, hg⟩ := log_chance_bends e.some (ahead_way (φ := φ) hS y d)
      (V := fun s => var (fun _ => 1) e.S (fun i => φ i y + s * φ i d) fun i => φ i d)
      (fun s => var_nonneg hS h1 _ _) fun _ _ _ => rfl
    refine ⟨g1, g2, fun s => ⟨(hg s).1, (hg s).2.1, (hg s).2.2 ?_⟩⟩
    by_contra hcon
    push Not at hcon
    obtain ⟨hv, hbz⟩ := hcon
    refine hd ((mem_levelK φ e).mpr (Or.inr ?_))
    -- no variance: one number on the survivors, and the deaths have it too
    have h2 : ∀ i ∈ e.S, ∀ j ∈ e.S, φ i d = φ j d := by
      by_contra hne; exact absurd (var_pos hS h1 (fun i => φ i y + s * φ i d) hne) (not_lt.mpr hv)
    obtain ⟨i0, hi0⟩ := hS
    have h3 : ∀ k ∈ e.R, φ k d = φ i0 d := by
      intro k hk
      rcases Finset.mem_union.mp hk with h | h
      · have h4 := hbz k h
        have h5 : mean (fun _ => 1) e.S (fun i => φ i y + s * φ i d) (fun i => φ i d) = φ i0 d := by
          rw [mean_congr (h := fun _ => φ i0 d) fun i hi => h2 i hi i0 hi0, mean_const ⟨i0, hi0⟩ h1]
        rw [h5] at h4; linarith
      · exact h2 k h i0 hi0
    exact fun i hi j hj => (h3 i hi).trans (h3 j hj).symm
  · -- level is never falling
    intro d hd i hi j hj
    have hd := ((mem_levelK φ e).mp hd).resolve_left hS0
    exact (hd j (e.S_sub hj) i (e.D_sub hi)).le
  · -- no rate of a death falls behind
    intro d hd y s t hst
    refine log_le_log (chance_pos _) (chance_mono fun j hj => ?_)
    have h2 := logSum_le (a := fun _ => 1) hS h1 (fun i => φ i y + s * φ i d) (y := fun i => (t - s) * φ i d)
      (c := (t - s) * φ j d) fun i hi => mul_le_mul_of_nonneg_left (hd j hj i hi) (sub_nonneg.mpr hst)
    have h3 : (fun i => φ i y + s * φ i d + (t - s) * φ i d) = fun i => φ i y + t * φ i d := by funext i; ring
    rw [h3] at h2
    simp only [hline]; linarith
  · -- one death falls behind one survivor
    intro d hd y
    have h2 : ∃ j ∈ e.D, ∃ i ∈ e.S, φ j d < φ i d := by
      by_contra hcon; push Not at hcon; exact hd fun i hi j hj => hcon i hi j hj
    obtain ⟨j, hj, i, hi, hlt⟩ := h2
    have h3 : ∀ s : ℝ, log (chance e.D (ahead φ e (y + s • d))) ≤ (φ j y - φ i y) + s * (φ j d - φ i d) := fun s => by
      have h4 : log (chance e.D (ahead φ e (y + s • d))) ≤ ahead φ e (y + s • d) j := by
        rw [log_le_iff_le_exp (chance_pos _)]; exact chance_le _ hj
      have h5 := logSum_ge (a := fun _ => 1) (R := e.S) h1 (fun i => φ i y + s * φ i d) hi
      rw [hline] at h4
      simp only [log_one, zero_add] at h5; linarith
    exact tendsto_atBot_mono h3 (tendsto_atBot_add_const_left _ _
      (tendsto_id.atTop_mul_const_of_neg (sub_neg.mpr hlt)))

/-- With one death the term is Breslow's without weights. -/
theorem one_death_exact {i : ι} (h : e.D = {i}) (y : E) : exactTies φ e y = breslow φ e (fun _ => 1) y := by
  have hr : ∀ k, (0 : ℝ) < exp (φ k y) := fun k => exp_pos _
  have hR : ∑ k ∈ e.R, exp (φ k y) = exp (φ i y) + ∑ k ∈ e.S, exp (φ k y) := by
    rw [Event.R, Finset.sum_union e.apart, h, Finset.sum_singleton]
  have hb : breslow φ e (fun _ => 1) y = φ i y - log (exp (φ i y) + ∑ k ∈ e.S, exp (φ k y)) := by
    rw [breslow]; simp only [one_mul]; rw [hR, h]; simp
  rw [hb]
  by_cases hS : e.S = ∅
  · rw [exactTies, ite_eq_left hS, hS]; simp
  have hS' := Finset.nonempty_of_ne_empty hS
  set L := ∑ k ∈ e.S, exp (φ k y) with hL
  have hL0 : 0 < L := Finset.sum_pos (fun k _ => hr k) hS'
  have h1 : comesFirst e.D e.S (fun k => exp (φ k y)) = exp (φ i y) / (exp (φ i y) + L) := by
    rw [comesFirst, h, ← hL]
    simp only [Finset.prod_singleton]
    set r := exp (φ i y) with hr'
    have hr0 : 0 < r := exp_pos _
    have i1 : IntegrableOn (fun t => exp (-(L * t))) (Ioi 0) := by
      simpa using exp_neg_integrableOn_Ioi 0 hL0
    have i2 : IntegrableOn (fun t => exp (-((L + r) * t))) (Ioi 0) := by
      simpa only [neg_mul] using exp_neg_integrableOn_Ioi 0 (add_pos hL0 hr0)
    have e1 : ∀ c : ℝ, 0 < c → ∫ t in Ioi (0 : ℝ), exp (-(c * t)) = 1 / c := fun c hc => by
      have h := integral_exp_mul_Ioi (neg_neg_of_pos hc) 0
      simp only [neg_mul, mul_zero, neg_zero, exp_zero] at h
      rw [h, neg_div_neg_eq]
    have e2 : ∀ t : ℝ, L * exp (-(L * t)) * (1 - exp (-(r * t))) = L * exp (-(L * t)) - L * exp (-((L + r) * t)) :=
      fun t => by
        have : exp (-((L + r) * t)) = exp (-(L * t)) * exp (-(r * t)) := by rw [← exp_add]; ring_nf
        rw [this]; ring
    simp only [e2]
    rw [integral_sub (i1.const_mul L) (i2.const_mul L), integral_const_mul, integral_const_mul, e1 L hL0,
      e1 _ (add_pos hL0 hr0)]
    field_simp; ring
  rw [exactTies, ite_eq_right hS, h1, log_div (hr i).ne' (by positivity), log_exp]

end terms

/-! ## That it is the chance -/

section chance
open ProbabilityTheory

lemma exp_surv {r : ℝ} (hr : 0 < r) (t : ℝ) : (expMeasure r).real (Ioi t) = if 0 ≤ t then exp (-(r * t)) else 1 := by
  haveI := isProbabilityMeasure_expMeasure hr
  have h1 := cdf_expMeasure_eq hr t
  rw [cdf_eq_real] at h1
  have h2 : (Ioi t) = (Iic t)ᶜ := by ext; simp
  rw [h2, probReal_compl_eq_one_sub measurableSet_Iic, h1]
  split_ifs <;> ring

variable {Ω : Type*} [MeasurableSpace Ω] {Pr : Measure Ω} [IsProbabilityMeasure Pr] {T : ι → Ω → ℝ} {r : ι → ℝ}

/-- `comesFirst` is the chance that every life of `D` ends before every life of `S`, for independent lives of which
the `i`-th is exponential with the rate `r i`. -/
theorem comesFirst_is_chance {D S : Finset ι} (hDS : Disjoint D S) (hS : S.Nonempty) (hr : ∀ i, 0 < r i)
    (hm : ∀ i, Measurable (T i)) (hind : iIndepFun T Pr) (hl : ∀ i, HasLaw (T i) (expMeasure (r i)) Pr) :
    Pr.real {ω | ∀ j ∈ D, ∀ i ∈ S, T j ω < T i ω} = comesFirst D S r := by
  set L := ∑ i ∈ S, r i with hL
  have hL0 : 0 < L := Finset.sum_pos (fun i _ => hr i) hS
  haveI := isProbabilityMeasure_expMeasure hL0
  -- the first of the survivors
  let m : Ω → ℝ := fun ω => S.inf' hS fun i => T i ω
  have hpre : ∀ t, m ⁻¹' Ioi t = ⋂ i ∈ S, T i ⁻¹' Ioi t := fun t => by
    ext ω; simp [m, Finset.lt_inf'_iff]
  have mm : Measurable m := measurable_of_Ioi fun t => by
    rw [hpre]; exact Finset.measurableSet_biInter _ fun i _ => hm i measurableSet_Ioi
  have hsurv : ∀ i t, Pr.real {ω | t < T i ω} = if 0 ≤ t then exp (-(r i * t)) else 1 := fun i t => by
    rw [← exp_surv (hr i) t, ← (hl i).map_eq, measureReal_def, measureReal_def, Measure.map_apply (hm i) measurableSet_Ioi]
    rfl
  have hmlaw : Pr.map m = expMeasure L := by
    refine Measure.eq_of_cdf _ _ ?_
    ext t
    rw [cdf_eq_real, cdf_eq_real, ← compl_Ioi, probReal_compl_eq_one_sub measurableSet_Ioi,
      probReal_compl_eq_one_sub measurableSet_Ioi, exp_surv hL0]
    congr 1
    rw [measureReal_def, Measure.map_apply mm measurableSet_Ioi, hpre,
      hind.meas_biInter fun i _ => ⟨_, measurableSet_Ioi, rfl⟩, ENNReal.toReal_prod]
    have : ∀ i ∈ S, (Pr (T i ⁻¹' Ioi t)).toReal = if 0 ≤ t then exp (-(r i * t)) else 1 := fun i _ => hsurv i t
    rw [Finset.prod_congr rfl this]
    split_ifs
    · rw [← exp_sum]; congr 1; rw [Finset.sum_neg_distrib, hL, Finset.sum_mul]
    · simp
  -- the deaths and the first survivor are independent
  let X : Ω → D → ℝ := fun ω j => T j ω
  have mX : Measurable X := measurable_pi_iff.mpr fun j => hm j.1
  have hi : IndepFun X m Pr := by
    have h1 := hind.indepFun_finset D S hDS hm
    have mg : Measurable fun v : S → ℝ => S.attach.inf' (Finset.attach_nonempty_iff.mpr hS) v :=
      measurable_of_Ioi fun t => by
        have : (fun v : S → ℝ => S.attach.inf' (Finset.attach_nonempty_iff.mpr hS) v) ⁻¹' Ioi t
            = ⋂ i ∈ S.attach, (fun v : S → ℝ => v i) ⁻¹' Ioi t := by ext v; simp [Finset.lt_inf'_iff]
        rw [this]
        exact Finset.measurableSet_biInter _ fun i _ => measurable_pi_apply i measurableSet_Ioi
    have h2 := h1.comp measurable_id mg
    convert h2 using 1
    rotate_left 1
    funext ω
    show S.inf' hS (fun i => T i ω) = S.attach.inf' (Finset.attach_nonempty_iff.mpr hS) fun i : S => T i ω
    refine le_antisymm ?_ ?_
    · exact Finset.le_inf' (Finset.attach_nonempty_iff.mpr hS) (fun i : S => T i ω)
        fun i _ => Finset.inf'_le (fun i => T i ω) i.2
    · exact Finset.le_inf' hS (fun i => T i ω)
        fun i hi => Finset.inf'_le (fun i : S => T i ω) (Finset.mem_attach _ ⟨i, hi⟩)
    · rfl
  have hset : {ω | ∀ j ∈ D, ∀ i ∈ S, T j ω < T i ω} = (fun ω => (X ω, m ω)) ⁻¹' {p | ∀ j, p.1 j < p.2} := by
    ext ω; simp [X, m, Finset.lt_inf'_iff]
  have ms : MeasurableSet {p : (D → ℝ) × ℝ | ∀ j, p.1 j < p.2} := by
    rw [ofPred_forall]
    exact MeasurableSet.iInter fun j => measurableSet_lt (by fun_prop) (by fun_prop)
  have hfail : ∀ t, 0 < t → Pr (X ⁻¹' {x | ∀ j, x j < t}) = ENNReal.ofReal (∏ j ∈ D, (1 - exp (-(r j * t)))) := by
    intro t ht
    have h1 : X ⁻¹' {x | ∀ j, x j < t} = ⋂ j ∈ D, T j ⁻¹' Iio t := by ext ω; simp [X]
    rw [h1, hind.meas_biInter fun i _ => ⟨_, measurableSet_Iio, rfl⟩, ENNReal.ofReal_prod_of_nonneg]
    · refine Finset.prod_congr rfl fun j _ => ?_
      haveI := isProbabilityMeasure_expMeasure (hr j)
      rw [← Measure.map_apply (hm j) measurableSet_Iio, (hl j).map_eq]
      have h2 : expMeasure (r j) (Iio t) = expMeasure (r j) (Iic t) := by
        rw [← Iio_union_right, measure_union (by simp) (measurableSet_singleton _)]
        have : expMeasure (r j) {t} = 0 := by
          rw [expMeasure, gammaMeasure]; exact withDensity_absolutelyContinuous _ _ (by simp)
        rw [this, add_zero]
      rw [h2, ← ofReal_cdf, cdf_expMeasure_eq (hr j), ite_eq_left ht.le]
    · exact fun j _ => sub_nonneg.mpr (exp_le_one_iff.mpr (by have := hr j; nlinarith))
  rw [hset, measureReal_def, ← Measure.map_apply (mX.prodMk mm) ms,
    (indepFun_iff_map_prod_eq_prod_map_map mX.aemeasurable mm.aemeasurable).mp hi, Measure.prod_apply_symm ms, hmlaw]
  have hdens : expMeasure L = volume.withDensity (exponentialPDF L) := rfl
  have hmeas : Measurable fun t => (Pr.map X) ((fun x => (x, t)) ⁻¹' {p : (D → ℝ) × ℝ | ∀ j, p.1 j < p.2}) :=
    measurable_measure_prodMk_right ms
  have hpdf : Measurable (exponentialPDF L) := (measurable_exponentialPDFReal L).ennreal_ofReal
  rw [hdens, lintegral_withDensity_eq_lintegral_mul _ hpdf hmeas]
  have hrest : ∀ t, (exponentialPDF L * fun t => (Pr.map X) ((fun x => (x, t)) ⁻¹' {p : (D → ℝ) × ℝ | ∀ j, p.1 j < p.2})) t
      = (Ici (0 : ℝ)).indicator (fun t => (exponentialPDF L * fun t =>
        (Pr.map X) ((fun x => (x, t)) ⁻¹' {p : (D → ℝ) × ℝ | ∀ j, p.1 j < p.2})) t) t := fun t => by
    by_cases ht : 0 ≤ t
    · rw [indicator_of_mem (mem_Ici.mpr ht)]
    · rw [indicator_of_notMem (by simpa using ht), Pi.mul_apply, exponentialPDF_of_neg (not_le.mp ht), zero_mul]
  rw [lintegral_congr hrest, lintegral_indicator measurableSet_Ici, setLIntegral_congr Ioi_ae_eq_Ici.symm, comesFirst,
    integral_eq_lintegral_of_nonneg_ae]
  · congr 1
    refine setLIntegral_congr_fun measurableSet_Ioi fun t ht => ?_
    have ht : 0 < t := ht
    rw [Pi.mul_apply, exponentialPDF_of_nonneg ht.le, ← hL, ENNReal.ofReal_mul (p := L * exp (-(L * t))) (by positivity),
      ← hfail t ht, Measure.map_apply mX (measurable_prodMk_right ms)]
    rfl
  · refine (ae_restrict_iff' measurableSet_Ioi).mpr (Eventually.of_forall fun t ht => ?_)
    have ht : 0 < t := ht
    refine mul_nonneg (by positivity) (Finset.prod_nonneg fun j _ => ?_)
    exact sub_nonneg.mpr (exp_le_one_iff.mpr (by have := hr j; nlinarith))
  · exact (Continuous.aestronglyMeasurable (by fun_prop))

end chance

end Surpyval.CoxExact

#print axioms Surpyval.CoxExact.exact_is_term

#print axioms Surpyval.CoxExact.exact_is_term
#print axioms Surpyval.CoxExact.one_death_exact
#print axioms Surpyval.CoxExact.comesFirst_is_chance
