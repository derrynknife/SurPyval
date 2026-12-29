import SurpyvalProofs.MultistateIntervals
import SurpyvalProofs.MultistateCauses
import SurpyvalProofs.MultistateIllnessBox

/-!
# Moves known only to lie between two times: the best answer, and a ceiling around a fit

Theorem 17 of `docs/proofs/multistate.rst`: part (b), the first half of (c), and the first half of (d). A rate can be 0, so what
is compared is the likelihood, a product of powers of chances.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory
open Surpyval.MultistateWindows

namespace Surpyval.MultistateIntervals

variable {S H ρ : Type*} [Fintype S] [DecidableEq S] [Fintype H] [DecidableEq H] [Fintype ρ]

/-- The likelihood. -/
noncomputable def lik (u : ρ → Hist S H) (src : H → S) (q : H → ℝ) : ℝ := ∏ i, (u i).chance src q ^ (u i).n

/-- Best rates, of which some can be 0. -/
def IsBest (u : ρ → Hist S H) (src : H → S) (q : H → ℝ) : Prop :=
  (∀ h, 0 ≤ q h) ∧ ∀ q', (∀ h, 0 ≤ q' h) → lik u src q' ≤ lik u src q

lemma rest_pos (u : Hist S H) (src : H → S) (q : H → ℝ) : 0 < exp (-u.spent (leave src q) 0)
    * ∏ j : {j // 0 < u.w j}, total (u.w j) (leave src q (u.st j.1.castSucc) - leave src q (u.st j.1.succ)) :=
  mul_pos (exp_pos _) (Finset.prod_pos fun j _ => total_pos j.2 _)

lemma chance_nonneg (u : Hist S H) (src : H → S) {q : H → ℝ} (hq : ∀ h, 0 ≤ q h) : 0 ≤ u.chance src q := by
  rw [chance_eq]; exact mul_nonneg (Finset.prod_nonneg fun j _ => hq _) (rest_pos u src q).le

lemma chance_pos_iff (u : Hist S H) (src : H → S) {q : H → ℝ} (hq : ∀ h, 0 ≤ q h) :
    0 < u.chance src q ↔ ∀ j, 0 < q (u.way j) := by
  rw [chance_eq, mul_pos_iff_of_pos_right (rest_pos u src q)]
  constructor
  · intro h j
    refine lt_of_le_of_ne (hq _) fun h0 => h.ne' (Finset.prod_eq_zero (Finset.mem_univ j) h0.symm)
  · exact fun h => Finset.prod_pos fun j _ => h j

lemma lik_nonneg (u : ρ → Hist S H) (src : H → S) {q : H → ℝ} (hq : ∀ h, 0 ≤ q h) : 0 ≤ lik u src q :=
  Finset.prod_nonneg fun i _ => rpow_nonneg (chance_nonneg _ _ hq) _

/-- It is above 0 exactly if every move that was seen has a rate above 0. -/
lemma lik_pos_iff {u : ρ → Hist S H} (hn : ∀ i, 0 < (u i).n) (src : H → S) {q : H → ℝ} (hq : ∀ h, 0 ≤ q h) :
    0 < lik u src q ↔ ∀ i j, 0 < q ((u i).way j) := by
  constructor
  · intro h i
    rw [← chance_pos_iff _ src hq]
    refine lt_of_le_of_ne (chance_nonneg _ _ hq) fun h0 => h.ne' (Finset.prod_eq_zero (Finset.mem_univ i) ?_)
    rw [← h0, zero_rpow (hn i).ne']
  · exact fun h => Finset.prod_pos fun i _ => rpow_pos_of_pos ((chance_pos_iff _ src hq).mpr (h i)) _

lemma log_lik {u : ρ → Hist S H} {src : H → S} {q : H → ℝ} (hq : ∀ h, 0 ≤ q h) (hpos : ∀ i j, 0 < q ((u i).way j)) :
    log (lik u src q) = logLik u src q := by
  have hc : ∀ i, 0 < (u i).chance src q := fun i => (chance_pos_iff _ src hq).mpr (hpos i)
  rw [lik, log_prod fun i _ => (rpow_pos_of_pos (hc i) _).ne', logLik]
  exact Finset.sum_congr rfl fun i _ => log_rpow (hc i) _

lemma leave_continuous (src : H → S) (r : S) : Continuous fun q : H → ℝ => leave src q r :=
  continuous_finsetSum _ fun h _ => by split_ifs <;> fun_prop

lemma total_continuous (w : ℝ) : Continuous (total w) :=
  continuous_iff_continuousAt.mpr fun κ => by
    have := (hasDerivAt_moment 0 w κ).continuousAt
    rwa [funext (moment_zero w)] at this

lemma lik_continuous {u : ρ → Hist S H} (hn : ∀ i, 0 < (u i).n) (src : H → S) : Continuous (lik u src) := by
  refine continuous_finsetProd _ fun i _ => (continuous_rpow_const (hn i).le).comp ?_
  have hs : Continuous fun q : H → ℝ => (u i).spent (leave src q) 0 := by
    unfold Hist.spent
    exact continuous_finsetSum _ fun k _ => (leave_continuous src _).mul continuous_const
  simp_rw [funext (chance_eq (u i) src)]
  refine (continuous_finsetProd _ fun j _ => by fun_prop).mul (Continuous.mul (continuous_exp.comp hs.neg) ?_)
  exact continuous_finsetProd _ fun j _ =>
      (total_continuous _).comp ((leave_continuous src _).sub (leave_continuous src _))

lemma moved_nonneg {u : ρ → Hist S H} (hn : ∀ i, 0 < (u i).n) (h : H) : 0 ≤ moved u h :=
  Finset.sum_nonneg fun i _ => mul_nonneg (hn i).le (Finset.sum_nonneg fun j _ => by split_ifs <;> norm_num)

lemma moved_pos {u : ρ → Hist S H} (hn : ∀ i, 0 < (u i).n) (i : ρ) (j : Fin (u i).m) : 0 < moved u ((u i).way j) := by
  refine Finset.sum_pos' (fun _ _ => mul_nonneg (hn _).le (Finset.sum_nonneg fun _ _ => by split_ifs <;> norm_num))
    ⟨i, Finset.mem_univ i, mul_pos (hn i) ?_⟩
  exact Finset.sum_pos' (fun j _ => by split_ifs <;> norm_num) ⟨j, Finset.mem_univ j, by simp⟩

lemma seen_of_moved {u : ρ → Hist S H} {h : H} (hm : moved u h ≠ 0) : ∃ i j, (u i).way j = h := by
  by_contra hall
  push Not at hall
  exact hm (Finset.sum_eq_zero fun i _ => by
    rw [Finset.sum_eq_zero fun j _ => ite_eq_right (hall i j), mul_zero])

/-- `D log x - T x` is bounded for `x ≥ 0`, and goes to `-∞` with `x`. -/
lemma rate_part {D T : ℝ} (hD : 0 < D) (hT : 0 < T) :
    (∃ M, ∀ x, 0 < x → D * log x - T * x ≤ M) ∧ Tendsto (fun x : ℝ => D * log x - T * x) atTop atBot := by
  constructor
  · refine ⟨D * log (D / T), fun x hx => ?_⟩
    have h1 := log_le_sub_one_of_pos (div_pos (mul_pos hT hx) hD)
    have e : T * x / D = x / (D / T) := by field_simp
    rw [e, log_div hx.ne' (div_pos hD hT).ne', ← e] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 hD.le
    have e2 : D * (T * x / D - 1) = T * x - D := by field_simp
    rw [e2] at h2
    linarith
  · have hlog : Tendsto (fun L : ℝ => D * (log L / L) - T) atTop (𝓝 (D * 0 - T)) :=
      ((isLittleO_log_id_atTop.tendsto_div_nhds_zero : Tendsto (fun x => log x / id x) atTop (𝓝 0)).const_mul _).sub_const _
    refine (tendsto_id.atTop_mul_neg (by linarith : D * 0 - T < 0) hlog).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with L hL
    simp only [id]; field_simp

/-- Every state that is left was left by some unit, and the units spent some time in it for certain. -/
def Enough (u : ρ → Hist S H) (src : H → S) : Prop := ∀ h, 0 < outOf u src (src h) ∧ 0 < least u (src h)

/-- **Theorem 17 (b)** of multistate.rst. If every `D_r > 0` and every `T_r > 0`, for the states `r` that are left, there are best rates. -/
theorem intervals_best_exists {u : ρ → Hist S H} {src dst : H → S} (hu : ∀ i, (u i).Legal src dst) (hE : Enough u src) :
    ∃ q, IsBest u src q := by
  have hn : ∀ i, 0 < (u i).n := fun i => (hu i).1
  set φ : S → ℝ → ℝ := fun r x => outOf u src r * log x - least u r * x
  have h1 : 0 < lik u src fun _ => 1 := (lik_pos_iff hn src fun _ => zero_le_one).mpr fun _ _ => one_pos
  -- a bound for each state, and how far its total can go
  have hM : ∀ h, ∃ M, ∀ x, 0 < x → φ (src h) x ≤ M := fun h => (rate_part (hE h).1 (hE h).2).1
  choose M hM using hM
  set W := ∑ i, (u i).n * ∑ j : {j // 0 < (u i).w j}, log ((u i).w j)
  -- the most that the others can add, one summand for each way
  classical
  let top : S → ℝ := fun r => if hr : ∃ h, src h = r then max (M hr.choose) 0 else 0
  have htop : ∀ h x, 0 < x → φ (src h) x ≤ top (src h) := fun h x hx => by
    have hr : ∃ h', src h' = src h := ⟨h, rfl⟩
    simp only [top, dite_eq_left hr]
    have := hM hr.choose x hx
    rw [hr.choose_spec] at this
    exact this.trans (le_max_left _ _)
  have htop0 : ∀ r, 0 ≤ top r := fun r => by simp only [top]; split_ifs; exacts [le_max_right _ _, le_rfl]
  have hfar : ∀ h, ∃ U, 0 < U ∧ ∀ x, U ≤ x → φ (src h) x < log (lik u src fun _ => 1) - W - ∑ r, top r := fun h => by
    obtain ⟨U, hU⟩ := eventually_atTop.mp ((rate_part (hE h).1 (hE h).2).2.eventually
      (eventually_lt_atBot (log (lik u src fun _ => 1) - W - ∑ r, top r)))
    exact ⟨max U 1, lt_max_of_lt_right one_pos, fun x hx => hU x ((le_max_left _ _).trans hx)⟩
  choose U hU0 hU using hfar
  have hbound : ∀ q : H → ℝ, (∀ h, 0 ≤ q h) → lik u src (fun _ => 1) ≤ lik u src q → ∀ h, q h ≤ U h := fun q hq hle h => by
    have hpos := (lik_pos_iff hn src hq).mp (lt_of_lt_of_le h1 hle)
    by_contra hlt
    push Not at hlt
    have hLh : U h ≤ leave src q (src h) := hlt.le.trans (le_leave hq h)
    have hl := log_le_log h1 hle
    rw [log_lik hq hpos, intervals_split u src hq hpos] at hl
    have hshare : ∑ h, moved u h * log (q h / leave src q (src h)) ≤ 0 := Finset.sum_nonpos fun h _ =>
      mul_nonpos_of_nonneg_of_nonpos (moved_nonneg hn h) (log_nonpos (div_nonneg (hq h) (leave_nonneg hq _))
        (div_le_one_of_le₀ (le_leave hq h) (leave_nonneg hq _)))
    have hpart := intervals_box_any hu (leave_nonneg hq) (M := fun r => if r = src h then φ (src h) (leave src q (src h)) else top r)
      fun r => by
        by_cases hr : r = src h
        · simp only [hr, ite_true]; exact le_rfl
        · simp only [hr, ite_false]
          by_cases hw : ∃ h', src h' = r
          · obtain ⟨h', rfl⟩ := hw
            -- this state was left, so its total is above 0
            obtain ⟨h'', h2⟩ : ∃ h'', src h'' = src h' ∧ moved u h'' ≠ 0 := by
              by_contra hall
              push Not at hall
              refine (hE h').1.ne' (Finset.sum_eq_zero fun k _ => ?_)
              split_ifs with hk
              · exact hall k hk
              · rfl
            obtain ⟨i, j, rfl⟩ := seen_of_moved h2.2
            exact htop h' _ (by rw [← h2.1]; exact lt_of_lt_of_le (hpos i j) (le_leave hq _))
          · have e0 : outOf u src r = 0 := Finset.sum_eq_zero fun k _ => ite_eq_right fun hk => hw ⟨k, hk⟩
            have e1 : leave src q r = 0 := Finset.sum_eq_zero fun k _ => ite_eq_right fun hk => hw ⟨k, hk⟩
            rw [e0, e1]; simpa using htop0 r
    have hsum : ∑ r, (if r = src h then φ (src h) (leave src q (src h)) else top r)
        ≤ φ (src h) (leave src q (src h)) + ∑ r, top r := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (src h)), ← Finset.add_sum_erase _ top (Finset.mem_univ (src h))]
      simp only [ite_true]
      have : ∑ r ∈ Finset.univ.erase (src h), (if r = src h then φ (src h) (leave src q (src h)) else top r)
          = ∑ r ∈ Finset.univ.erase (src h), top r :=
        Finset.sum_congr rfl fun r hr => ite_eq_right (Finset.ne_of_mem_erase hr)
      rw [this]; linarith [htop0 (src h)]
    linarith [hU h _ hLh]
  -- the best over the closed box is the best
  have hcomp : IsCompact (Set.pi univ fun h => Icc (0 : ℝ) (max (U h) 1)) := isCompact_univ_pi fun _ => isCompact_Icc
  have hmem : (fun _ => (1 : ℝ)) ∈ Set.pi univ fun h => Icc (0 : ℝ) (max (U h) 1) :=
    fun h _ => ⟨zero_le_one, le_max_right _ _⟩
  obtain ⟨q, hq, hmax⟩ := hcomp.exists_isMaxOn ⟨_, hmem⟩ (lik_continuous hn src).continuousOn
  refine ⟨q, fun h => (hq h (mem_univ h)).1, fun q' hq' => ?_⟩
  by_cases h : lik u src (fun _ => 1) ≤ lik u src q'
  · exact isMaxOn_iff.mp hmax q' fun k _ => ⟨hq' k, (hbound q' hq' h k).trans (le_max_left _ _)⟩
  · exact (not_le.mp h).le.trans (isMaxOn_iff.mp hmax _ hmem)

/-! ## (d), around a fit -/

/-- **Theorem 17 (d)** of multistate.rst, a box of the total rates with the middle `c` and the half widths `R`: the part of `ℓ` that depends on the
totals is at most its value at `c`, the sizes of its slopes there times the half widths, and `(R_r + R_s)² w² / 24` for each interval of a
move from `r` to `s`. (A final state has the total 0 and the half width 0.) -/
theorem intervals_box_near {u : ρ → Hist S H} {src : H → S} (hn : ∀ i, 0 < (u i).n) {c L R : S → ℝ}
    (hc : ∀ r, 0 < outOf u src r → 0 < c r ∧ 0 < L r) (hR : ∀ r, |L r - c r| ≤ R r) :
    ∃ d : S → ℝ, (∀ r, HasDerivAt (fun x => ofTotals u src (Function.update c r x)) (d r) (c r)) ∧
      ofTotals u src L ≤ ofTotals u src c + ∑ r, |d r| * R r
        + ∑ i, (u i).n * ∑ j : {j // 0 < (u i).w j}, (R ((u i).st j.1.castSucc) + R ((u i).st j.1.succ)) ^ 2 * (u i).w j ^ 2 / 24 := by
  have hout : ∀ r, 0 ≤ outOf u src r := fun r => Finset.sum_nonneg fun h _ => by
    split_ifs; exacts [moved_nonneg hn h, le_rfl]
  set mn : ∀ i, {j // 0 < (u i).w j} → ℝ := fun i j => meanIn ((u i).w j) (c ((u i).st j.1.castSucc) - c ((u i).st j.1.succ))
  set d : S → ℝ := fun r => (outOf u src r / c r - timeB u r) + ∑ i, (u i).n * ∑ j : {j // 0 < (u i).w j},
    -mn i j * ((if (u i).st j.1.castSucc = r then 1 else 0) - (if (u i).st j.1.succ = r then 1 else 0))
  refine ⟨d, fun r => ?_, ?_⟩
  · have hup : ∀ s, HasDerivAt (fun x => Function.update c r x s) (if s = r then 1 else 0) (c r) := fun s => by
      by_cases h : s = r
      · subst h
        have e : (fun x => Function.update c s x s) = id := by ext x; simp
        rw [e, ite_eq_left rfl]; exact hasDerivAt_id _
      · simpa [h] using hasDerivAt_const (c r) (c s)
    have hself : Function.update c r (c r) = c := Function.update_eq_self r c
    have h1 : ∀ s, HasDerivAt (fun x => outOf u src s * log (Function.update c r x s) - timeB u s * Function.update c r x s)
        (if s = r then outOf u src r / c r - timeB u r else 0) (c r) := fun s => by
      by_cases h : s = r
      · subst h
        have e : (fun x => outOf u src s * log (Function.update c s x s) - timeB u s * Function.update c s x s)
            = fun x => outOf u src s * log x - timeB u s * x := by ext x; simp
        rw [e, ite_eq_left rfl]
        rcases eq_or_lt_of_le (hout s) with h0 | h0
        · rw [← h0]
          simpa using ((hasDerivAt_id (c s)).const_mul (timeB u s)).fun_neg
        · exact (((hasDerivAt_log (hc s h0).1.ne').const_mul _).sub ((hasDerivAt_id (c s)).const_mul _)).congr_deriv (by
            rw [mul_one, div_eq_mul_inv])
      · rw [ite_eq_right h]
        have e : (fun x => outOf u src s * log (Function.update c r x s) - timeB u s * Function.update c r x s)
            = fun _ => outOf u src s * log (c s) - timeB u s * c s := by ext x; simp [h]
        rw [e]; exact hasDerivAt_const _ _
    have h2 : HasDerivAt (fun x => windows u (Function.update c r x)) (∑ i, (u i).n * ∑ j : {j // 0 < (u i).w j},
        -mn i j * ((if (u i).st j.1.castSucc = r then 1 else 0) - (if (u i).st j.1.succ = r then 1 else 0))) (c r) := by
      refine HasDerivAt.fun_sum fun i _ => (HasDerivAt.fun_sum fun j _ => ?_).const_mul _
      have h3 := (hup ((u i).st j.1.castSucc)).sub (hup ((u i).st j.1.succ))
      have h4 := hasDerivAt_logTotal j.2 (Function.update c r (c r) ((u i).st j.1.castSucc) - Function.update c r (c r) ((u i).st j.1.succ))
      have h5 := HasDerivAt.comp (c r) h4 h3
      rw [hself] at h5
      exact h5
    have h3 := (HasDerivAt.fun_sum fun s (_ : s ∈ Finset.univ) => h1 s).add h2
    rw [Finset.sum_ite_eq' Finset.univ r fun _ => outOf u src r / c r - timeB u r, ite_eq_left (Finset.mem_univ r)] at h3
    exact h3
  · -- the logs lie below their tangents, and each window below its own by Taylor's formula
    have h1 : ∑ r, (outOf u src r * log (L r) - timeB u r * L r)
        ≤ ∑ r, (outOf u src r * log (c r) - timeB u r * c r) + ∑ r, (outOf u src r / c r - timeB u r) * (L r - c r) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun r _ => ?_
      rcases eq_or_lt_of_le (hout r) with h0 | h0
      · rw [← h0]; apply le_of_eq; ring
      · have h2 := mul_le_mul_of_nonneg_left (MultistateIllness.log_tangent (hc r h0).2 (hc r h0).1) h0.le
        have e : outOf u src r / c r * (L r - c r) = outOf u src r * ((L r - c r) / c r) := by ring
        rw [sub_mul, e]; linarith
    have h2 : windows u L ≤ windows u c + (∑ i, (u i).n * ∑ j : {j // 0 < (u i).w j},
        -mn i j * ((L ((u i).st j.1.castSucc) - c ((u i).st j.1.castSucc)) - (L ((u i).st j.1.succ) - c ((u i).st j.1.succ))))
        + ∑ i, (u i).n * ∑ j : {j // 0 < (u i).w j}, (R ((u i).st j.1.castSucc) + R ((u i).st j.1.succ)) ^ 2 * (u i).w j ^ 2 / 24 := by
      rw [windows, windows, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun i _ => ?_
      rw [← mul_add, ← mul_add, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ => ?_) (hn i).le
      set r := (u i).st j.1.castSucc
      set s := (u i).st j.1.succ
      have h3 := MultistateIllness.logTotal_taylor j.2 (c r - c s) ((L r - c r) - (L s - c s))
      rw [show c r - c s + ((L r - c r) - (L s - c s)) = L r - L s by ring] at h3
      have a1 := abs_le.mp (hR r)
      have a2 := abs_le.mp (hR s)
      have h4 : ((L r - c r) - (L s - c s)) ^ 2 ≤ (R r + R s) ^ 2 := sq_le_sq' (by linarith) (by linarith)
      have h5 := mul_le_mul_of_nonneg_left h4 (sq_nonneg ((u i).w j))
      simp only [mn]
      linarith
    have h3 : (∑ i, (u i).n * ∑ j : {j // 0 < (u i).w j},
        -mn i j * ((L ((u i).st j.1.castSucc) - c ((u i).st j.1.castSucc)) - (L ((u i).st j.1.succ) - c ((u i).st j.1.succ))))
        = ∑ r, (∑ i, (u i).n * ∑ j : {j // 0 < (u i).w j},
            -mn i j * ((if (u i).st j.1.castSucc = r then 1 else 0) - (if (u i).st j.1.succ = r then 1 else 0))) * (L r - c r) := by
      simp_rw [Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp_rw [mul_assoc]
      rw [← Finset.mul_sum]
      congr 1
      simp_rw [Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp_rw [mul_assoc]
      rw [← Finset.mul_sum]
      congr 1
      simp [sub_mul, Finset.sum_sub_distrib, ite_mul]
    have h4 : ∑ r, d r * (L r - c r) ≤ ∑ r, |d r| * R r := Finset.sum_le_sum fun r _ => MultistateIllness.mul_le_abs _ _ (hR r)
    have h5 : ∑ r, d r * (L r - c r) = ∑ r, (outOf u src r / c r - timeB u r) * (L r - c r)
        + ∑ r, (∑ i, (u i).n * ∑ j : {j // 0 < (u i).w j},
            -mn i j * ((if (u i).st j.1.castSucc = r then 1 else 0) - (if (u i).st j.1.succ = r then 1 else 0))) * (L r - c r) := by
      rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun r _ => by simp only [d]; ring
    unfold ofTotals
    linarith

end Surpyval.MultistateIntervals

#print axioms Surpyval.MultistateIntervals.intervals_best_exists
#print axioms Surpyval.MultistateIntervals.intervals_box_near
