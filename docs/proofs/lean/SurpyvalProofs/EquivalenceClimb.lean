import SurpyvalProofs.EquivalenceExponential
import SurpyvalProofs.EquivalenceService
import SurpyvalProofs.FirstPageClimb
import SurpyvalProofs.GeneralBest

/-!
# A climb arrives

`docs/proofs/equivalence_ageing.rst`, Theorem 10: where the Exponential on two clocks (Theorem 4) or the Exponential life with an exponential rate since a service (Theorem 6) has its one best answer, the climb of "Proofs That a Fit Has a Solution", Theorem 4, goes to
it. The parameters are `(u, v)`, the rates on the two clocks, or `(a, b)`, the log of the rate and `b`.
-/

open Real Set Filter Topology Metric

namespace Surpyval.EquivalenceClimb

open Surpyval.FirstPageClimb

/-! ## Any strictly concave function -/

section General

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- Around its highest place a strictly concave function falls at least along a straight line: the places as good as any one place are bounded. -/
lemma level_bounded {D : Set E} {f : E → ℝ} (hf : StrictConcaveOn ℝ D f) {x' : E} {e : ℝ} (he : 0 < e) (hball : closedBall x' e ⊆ D) (hc : ContinuousOn f (closedBall x' e))
    (hbest : ∀ y ∈ D, f y ≤ f x') (c : ℝ) : ∃ R, ∀ y ∈ D, c ≤ f y → y ∈ closedBall x' R := by
  have hx' : x' ∈ D := hball (mem_closedBall_self he.le)
  have lt : ∀ y ∈ D, y ≠ x' → f y < f x' := fun y hy hne => Surpyval.GeneralBest.highest_lt hf ⟨hx', hbest⟩ hy hne
  rcases (sphere x' e).eq_empty_or_nonempty with h0 | h0
  · refine ⟨0, fun y _ _ => ?_⟩
    by_contra hy
    have hne : y ≠ x' := fun h => hy (by rw [h]; simp)
    have hn : 0 < ‖y - x'‖ := norm_pos_iff.2 (sub_ne_zero.2 hne)
    have : x' + (e / ‖y - x'‖) • (y - x') ∈ sphere x' e := by
      rw [mem_sphere_iff_norm, add_sub_cancel_left, norm_smul, norm_div, norm_norm, norm_of_nonneg he.le]; field_simp
    rw [h0] at this; exact this
  obtain ⟨z, hz, hmax⟩ := (isCompact_sphere x' e).exists_isMaxOn h0 (hc.mono sphere_subset_closedBall)
  have hzne : z ≠ x' := fun h => by rw [h, mem_sphere, dist_self] at hz; exact he.ne hz
  have hd : 0 < f x' - f z := sub_pos.2 (lt z (hball (sphere_subset_closedBall hz)) hzne)
  refine ⟨max e (e * (f x' - c) / (f x' - f z)), fun y hy hcy => ?_⟩
  rw [mem_closedBall_iff_norm]
  rcases le_or_gt ‖y - x'‖ e with h | h
  · exact h.trans (le_max_left _ _)
  · refine le_trans ?_ (le_max_right _ _)
    have hn : 0 < ‖y - x'‖ := he.trans h
    set t := e / ‖y - x'‖ with ht
    have t0 : 0 < t := by positivity
    have t1 : t ≤ 1 := (div_le_one hn).2 h.le
    have hs : (1 - t) • x' + t • y ∈ sphere x' e := by
      have : (1 - t) • x' + t • y - x' = t • (y - x') := by module
      rw [mem_sphere_iff_norm, this, norm_smul, norm_of_nonneg t0.le, ht]; field_simp
    have h1 := hf.concaveOn.2 hx' hy (by linarith : 0 ≤ 1 - t) t0.le (by ring)
    have h2 : f ((1 - t) • x' + t • y) ≤ f z := hmax hs
    simp only [smul_eq_mul] at h1
    have h3 : t * (f x' - f y) ≥ f x' - f z := by linarith
    rw [le_div_iff₀ hd]
    have h4 : ‖y - x'‖ * t = e := by rw [ht]; field_simp
    calc ‖y - x'‖ * (f x' - f z) ≤ ‖y - x'‖ * (t * (f x' - f y)) := mul_le_mul_of_nonneg_left h3 hn.le
      _ = e * (f x' - f y) := by rw [← mul_assoc, h4]
      _ ≤ e * (f x' - c) := mul_le_mul_of_nonneg_left (by linarith) he.le

/-- A climb goes to the highest place of a strictly concave function, if the places as good as its start do not reach the edge of the parameters. -/
theorem climb_concave {U D : Set E} {f : E → ℝ} (hU : IsOpen U) (hUc : Convex ℝ U) (hUD : U ⊆ D) (hf : StrictConcaveOn ℝ D f) (hs : ContDiffOn ℝ 2 f U) {x' : E} (hx' : x' ∈ U)
    (hbest : ∀ y ∈ D, f y ≤ f x') {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → E →ₗ[ℝ] E} {x : ℕ → E} (hx : IsClimb U f lo hi P x) (h0 : x 0 ∈ U)
    (hcl : ∀ R, IsClosed ({y ∈ U | f (x 0) ≤ f y} ∩ closedBall x' R)) : Tendsto x atTop (𝓝 x') := by
  obtain ⟨e, he, hball⟩ := nhds_basis_closedBall.mem_iff.1 (hU.mem_nhds hx')
  obtain ⟨R, hR⟩ := level_bounded hf he (hball.trans hUD) (hs.continuousOn.mono hball) hbest (f (x 0))
  have hR' : ∀ y ∈ {y ∈ U | f (x 0) ≤ f y}, y ∈ closedBall x' R := fun y hy => hR y (hUD hy.1) hy.2
  have hK : IsCompact {y ∈ U | f (x 0) ≤ f y} := by
    have e1 : {y ∈ U | f (x 0) ≤ f y} = {y ∈ U | f (x 0) ≤ f y} ∩ closedBall x' R :=
      (inter_eq_left.2 hR').symm
    rw [e1]
    exact (isCompact_closedBall x' R).of_isClosed_subset (hcl R) inter_subset_right
  refine climb_converges hU hs hlo hx h0 hK fun y hy hzero => ?_
  have hfU : StrictConcaveOn ℝ U f := hf.subset hUD hUc
  refine Surpyval.GeneralBest.highest_unique hfU (Surpyval.GeneralBest.highest_of_flat hfU.concaveOn hy fun w _ => ?_) ⟨hx', fun w hw => hbest w (hUD hw)⟩
  have h1 : HasDerivAt (fun t : ℝ => y + t • (w - y)) (w - y) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (w - y)).const_add y
  have h2 : HasFDerivAt f (fderiv ℝ f y) (y + (0 : ℝ) • (w - y)) := by
    simpa using ((hs.contDiffAt (hU.mem_nhds hy)).differentiableAt (by norm_num)).hasFDerivAt
  simpa [hzero, Function.comp_def] using h2.comp_hasDerivAt (0 : ℝ) h1

end General

/-! ## Two numbers as a place in the plane -/

abbrev Plane := EuclideanSpace ℝ (Fin 2)

def pair (x : Plane) : ℝ × ℝ := (x 0, x 1)

lemma pair_combo (x y : Plane) (a b : ℝ) : pair (a • x + b • y) = a • pair x + b • pair y := by
  simp [pair]

lemma pair_inj : Function.Injective pair := fun x y h => by
  ext i; fin_cases i
  · exact congrArg Prod.fst h
  · exact congrArg Prod.snd h

lemma strict_pair {D : Set (ℝ × ℝ)} {f : ℝ × ℝ → ℝ} (h : StrictConcaveOn ℝ D f) : StrictConcaveOn ℝ (pair ⁻¹' D) (f ∘ pair) := by
  refine ⟨fun x hx y hy a b ha hb hab => ?_, fun x hx y hy hne a b ha hb hab => ?_⟩
  · rw [mem_preimage, pair_combo]; exact h.1 hx hy ha hb hab
  · simp only [Function.comp, pair_combo]; exact h.2 hx hy (fun e => hne (pair_inj e)) ha hb hab

/-! ## Since a service -/

section Service

open Surpyval.EquivalenceService

variable {ι φ : Type*} [Fintype ι] [Fintype φ] {D : Watched ι φ} {s0 s1 : ℝ}

lemma smooth_piece (lo hi : ℝ) : ContDiff ℝ 2 (piece lo hi) :=
  ContDiff.parametric_intervalIntegral (f := fun p : ℝ × ℝ => exp (p.1 * p.2)) (by fun_prop)

lemma smooth_service : ContDiff ℝ 2 (D.ell ∘ pair) := by
  have h0 : ContDiff ℝ 2 fun x : Plane => x 0 := by fun_prop
  have h1 : ContDiff ℝ 2 fun x : Plane => x 1 := by fun_prop
  have hV : ContDiff ℝ 2 D.V := ContDiff.sum fun j _ => contDiff_const.mul (smooth_piece _ _)
  exact ((contDiff_const.mul h0).add (h1.mul contDiff_const)).sub (h0.exp.mul (hV.comp h1))

/-- **Theorem 10** of equivalence_ageing.rst, for Theorem 6: where there is a best answer, a climb goes to it from any start. -/
theorem service_climb_arrives (h : D.Legal) (he : D.Ends s0 s1) {x' : Plane} (hbest : ∀ y, D.ell y ≤ D.ell (pair x')) {lo hi : ℝ} (hlo : 0 < lo)
    {P : ℕ → Plane →ₗ[ℝ] Plane} {x : ℕ → Plane} (hx : IsClimb univ (D.ell ∘ pair) lo hi P x) : Tendsto x atTop (𝓝 x') :=
  climb_concave isOpen_univ convex_univ (subset_univ _) (by simpa using strict_pair (ell_strict h he)) smooth_service.contDiffOn (mem_univ _) (fun y _ => hbest _) hlo hx (mem_univ _)
    fun R => by
      have : {y ∈ (univ : Set Plane) | (D.ell ∘ pair) (x 0) ≤ (D.ell ∘ pair) y} = {y | (D.ell ∘ pair) (x 0) ≤ (D.ell ∘ pair) y} := by ext y; simp
      rw [this]; exact (isClosed_le continuous_const smooth_service.continuous).inter isClosed_closedBall

end Service

/-! ## Two clocks -/

section Clocks

open Surpyval.EquivalenceExponential

variable {ι : Type*} [Fintype ι] {n : ι → ℝ} {d : ι → Known} {e : ι → ℝ × ℝ}

lemma smooth_haz (r : ℝ × ℝ) : ContDiff ℝ 2 fun x : Plane => haz (pair x) r := by unfold haz pair; fun_prop

lemma smooth_clocks {y : Plane} (hy : ∀ i r, (d i).logOf = some r → 0 < haz (pair y) r) : ContDiffAt ℝ 2 (ell n d e ∘ pair) y := by
  have hs := fun r => (smooth_haz r).contDiffAt (x := y)
  have hlog : ∀ r, 0 < haz (pair y) r → ContDiffAt ℝ 2 (fun x : Plane => log (1 - exp (-haz (pair x) r))) y := fun r hr => by
    refine (contDiffAt_const.sub (hs r).neg.exp).log ?_
    have : exp (-haz (pair y) r) < 1 := exp_lt_one_iff.2 (by linarith)
    linarith
  refine ContDiffAt.sum fun i _ => contDiffAt_const.mul (ContDiffAt.add ?_ (hs (e i)))
  have hi := hy i
  cases hk : d i with
  | failedAt r => rw [hk] at hi; exact ((hs r).log (hi r rfl).ne').sub (hs r)
  | running r => exact (hs r).neg
  | failedBy r => rw [hk] at hi; exact hlog r (hi r rfl)
  | failedBetween l r =>
    rw [hk] at hi
    refine (hs l).neg.add ?_
    have := hlog (r - l) (hi _ rfl)
    simpa only [haz_sub] using this

/-- What a row can add at most where no hazard is above `H`, and what is left of it where the hazard whose log is taken is small. -/
lemma val_high (k : Known) {x : ℝ × ℝ} {H : ℝ} (hH0 : 0 ≤ H) (hH : ∀ r, k = .running r ∨ k = .failedAt r ∨ (∃ q, k = .failedBetween r q) → |haz x r| ≤ H) (hp : ∀ r, k.logOf = some r → 0 < haz x r) :
    k.val x ≤ H ∧ ∀ r, k.logOf = some r → k.val x ≤ H + log (haz x r) := by
  have low : ∀ c : ℝ, 0 < c → log (1 - exp (-c)) ≤ log c ∧ log (1 - exp (-c)) ≤ 0 := fun c hc => by
    have h1 : exp (-c) < 1 := exp_lt_one_iff.2 (by linarith)
    have h2 := add_one_le_exp (-c)
    exact ⟨log_le_log (by linarith) (by linarith), log_nonpos (by linarith) (by linarith [exp_pos (-c)])⟩
  cases k with
  | failedAt r =>
    have h := hp r rfl
    have h1 := log_le_sub_one_of_pos h
    refine ⟨by simp only [Known.val]; linarith, fun q hq => ?_⟩
    obtain rfl : r = q := by simpa [Known.logOf] using hq
    simp only [Known.val]; linarith
  | running r =>
    refine ⟨?_, fun q hq => by simp [Known.logOf] at hq⟩
    simp only [Known.val]; linarith [neg_abs_le (haz x r), hH r (.inl rfl)]
  | failedBy r =>
    have h := low _ (hp r rfl)
    refine ⟨by simp only [Known.val]; linarith, fun q hq => ?_⟩
    obtain rfl : r = q := by simpa [Known.logOf] using hq
    simp only [Known.val]; linarith
  | failedBetween l r =>
    have h0 := hp _ rfl
    have h := low _ h0
    rw [haz_sub] at h
    have h1 := hH l (.inr (.inr ⟨r, rfl⟩))
    have h2 := neg_abs_le (haz x l)
    refine ⟨by simp only [Known.val]; linarith, fun q hq => ?_⟩
    obtain rfl : r - l = q := by simpa [Known.logOf] using hq
    rw [haz_sub]; simp only [Known.val]; linarith

/-- The places in a ball as good as `c` keep every hazard whose log is taken above a number above 0. -/
lemma keeps (hn : ∀ i, 0 < n i) (x' : Plane) (R c : ℝ) : ∃ delta : ι → ℝ, (∀ i, 0 < delta i) ∧
    ∀ y ∈ closedBall x' R, pair y ∈ Dom d → c ≤ ell n d e (pair y) → ∀ i r, (d i).logOf = some r → delta i ≤ haz (pair y) r := by
  classical
  -- one bound for all hazards in the ball
  have bd : ∀ r : ℝ × ℝ, ∃ H, ∀ y ∈ closedBall x' R, |haz (pair y) r| ≤ H := fun r => by
    obtain ⟨H, hH⟩ := (isCompact_closedBall x' R).exists_bound_of_continuousOn (smooth_haz r).continuous.continuousOn
    exact ⟨H, fun y hy => by simpa using hH y hy⟩
  choose B hB using bd
  let main : Known → ℝ := fun | .failedAt r => B r | .running r => B r | .failedBy _ => 0 | .failedBetween l _ => B l
  set H : ℝ := ∑ i, (|main (d i)| + |B (e i)|) with hHdef
  have each : ∀ i, |main (d i)| + |B (e i)| ≤ H := fun i => Finset.single_le_sum (f := fun i => |main (d i)| + |B (e i)|) (fun _ _ => by positivity) (Finset.mem_univ i)
  have H0 : 0 ≤ H := Finset.sum_nonneg fun _ _ => by positivity
  have nn : ∀ i, (0 : ℝ) ≤ n i := fun i => (hn i).le
  refine ⟨fun i => exp ((c - ∑ j ∈ Finset.univ.erase i, n j * (H + H)) / n i - (H + H)), fun i => exp_pos _, fun y hy hD hc i r hr => ?_⟩
  have hi := fun j => val_high (d j) (x := pair y) H0 (fun r hr => by
    have h1 : B r ≤ |main (d j)| := by
      rcases hr with h | h | ⟨q, h⟩ <;> rw [h] <;> exact le_abs_self _
    linarith [hB r y hy, each j, abs_nonneg (B (e j))]) (hD.2.2 j)
  have ent : ∀ j, haz (pair y) (e j) ≤ H := fun j => by
    linarith [hB (e j) y hy, le_abs_self (haz (pair y) (e j)), each j, abs_nonneg (main (d j)), le_abs_self (B (e j))]
  have h1 : ell n d e (pair y) = n i * ((d i).val (pair y) + haz (pair y) (e i)) + ∑ j ∈ Finset.univ.erase i, n j * ((d j).val (pair y) + haz (pair y) (e j)) := by
    exact (Finset.add_sum_erase Finset.univ (fun j => n j * ((d j).val (pair y) + haz (pair y) (e j))) (Finset.mem_univ i)).symm
  have h2 : ∑ j ∈ Finset.univ.erase i, n j * ((d j).val (pair y) + haz (pair y) (e j)) ≤ ∑ j ∈ Finset.univ.erase i, n j * (H + H) :=
    Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (add_le_add (hi j).1 (ent j)) (nn j)
  have h3 : n i * ((d i).val (pair y) + haz (pair y) (e i)) ≤ n i * (H + log (haz (pair y) r) + H) := mul_le_mul_of_nonneg_left (add_le_add ((hi i).2 r hr) (ent i)) (nn i)
  have hp := hD.2.2 i r hr
  rw [← le_log_iff_exp_le hp, sub_le_iff_le_add, div_le_iff₀ (hn i)]
  nlinarith

/-- **Theorem 10** of equivalence_ageing.rst, for Theorem 4. Let the readings of two failures (or units found failed, or widths of intervals) not be in one proportion, and let there be a best answer with `k > 0`: both rates above 0. Then a climb goes to it from any
start with both rates above 0 that is better than every place at which one of the two is 0. -/
theorem two_clocks_climb_arrives (hn : ∀ i, 0 < n i) (hr : ∀ i r, (d i).logOf = some r → 0 ≤ r.1 ∧ 0 ≤ r.2 ∧ r ≠ 0)
    (hprop : ∃ i j p q, (d i).logOf = some p ∧ (d j).logOf = some q ∧ p.1 * q.2 ≠ p.2 * q.1) {x' : Plane} (hx' : 0 < x' 0 ∧ 0 < x' 1)
    (hbest : ∀ y ∈ Dom d, 0 < y.1 → ell n d e y ≤ ell n d e (pair x')) {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → Plane →ₗ[ℝ] Plane} {x : ℕ → Plane}
    (hx : IsClimb {y | 0 < y 0 ∧ 0 < y 1} (ell n d e ∘ pair) lo hi P x) (h0 : 0 < x 0 0 ∧ 0 < x 0 1)
    (hstart : ∀ y ∈ Dom d, y.1 = 0 ∨ y.2 = 0 → ell n d e y < ell n d e (pair (x 0))) : Tendsto x atTop (𝓝 x') := by
  obtain ⟨strict, one⟩ := (two_clocks_exponential hn d e).2 hprop
  set U : Set Plane := {y | 0 < y 0 ∧ 0 < y 1} with hUdef
  have c0 : Continuous fun y : Plane => y 0 := by fun_prop
  have c1 : Continuous fun y : Plane => y 1 := by fun_prop
  have hU : IsOpen U := IsOpen.inter (s := {y : Plane | (0 : ℝ) < y 0}) (t := {y : Plane | (0 : ℝ) < y 1}) (isOpen_lt continuous_const c0) (isOpen_lt continuous_const c1)
  have hUD : U ⊆ pair ⁻¹' Dom d := fun y hy => ⟨hy.1.le, hy.2.le, fun i r h => by
    obtain ⟨a, b, hne⟩ := hr i r h
    change 0 < y 0 * r.1 + y 1 * r.2
    rcases a.eq_or_lt with ha | ha
    · have : 0 < r.2 := b.lt_of_ne fun hb => hne (Prod.ext ha.symm hb.symm)
      have := mul_pos hy.2 this; have := mul_nonneg hy.1.le a; linarith
    · have := mul_pos hy.1 ha; have := mul_nonneg hy.2.le b; linarith⟩
  have hUc : Convex ℝ U := by
    intro y hy z hz a b ha hb hab
    have mix : ∀ p q : ℝ, 0 < p → 0 < q → 0 < a * p + b * q := fun p q hp hq => by
      rcases ha.eq_or_lt with rfl | h
      · rw [zero_add] at hab; subst hab; linarith
      · have := mul_pos h hp; have := mul_nonneg hb hq.le; linarith
    exact ⟨by simpa using mix _ _ hy.1 hz.1, by simpa using mix _ _ hy.2 hz.2⟩
  -- the best of the model is the best on the whole of `Dom`
  have top : ∀ y ∈ Dom d, ell n d e y ≤ ell n d e (pair x') := by
    have hloc : IsLocalMaxOn (ell n d e) (Dom d) (pair x') := by
      have : ∀ᶠ y in 𝓝[Dom d] pair x', 0 < y.1 := nhdsWithin_le_nhds (continuous_fst.continuousAt.eventually (lt_mem_nhds hx'.1))
      filter_upwards [this, self_mem_nhdsWithin] with y h1 h2 using hbest y h2 h1
    intro y hy
    rcases eq_or_ne y (pair x') with h | h
    · rw [h]
    · exact (one _ (hUD hx') hloc y hy h).le
  refine climb_concave hU hUc hUD (strict_pair strict) (fun y hy => (smooth_clocks (hUD hy).2.2).contDiffWithinAt) hx' (fun y hy => top _ hy) hlo hx h0 fun R => ?_
  obtain ⟨delta, d0, hd⟩ := keeps (e := e) hn x' R (ell n d e (pair (x 0)))
  set C : Set Plane := {y | 0 ≤ y 0} ∩ {y | 0 ≤ y 1} ∩ ⋂ (i) (r) (_ : (d i).logOf = some r), {y | delta i ≤ haz (pair y) r} with hC
  have hCc : IsClosed C := ((isClosed_le continuous_const c0).inter (isClosed_le continuous_const c1)).inter
    (isClosed_iInter fun i => isClosed_iInter fun r => isClosed_iInter fun _ => isClosed_le continuous_const (smooth_haz r).continuous)
  have hCpos : ∀ y ∈ C, ∀ i r, (d i).logOf = some r → 0 < haz (pair y) r := fun y hy i r hi => by
    have := hy.2; simp only [mem_iInter] at this; exact (d0 i).trans_le (this i r hi)
  have hcont : ContinuousOn (ell n d e ∘ pair) C := fun y hy => (smooth_clocks (hCpos y hy)).continuousAt.continuousWithinAt
  have e1 : {y ∈ U | (ell n d e ∘ pair) (x 0) ≤ (ell n d e ∘ pair) y} ∩ closedBall x' R = (C ∩ (ell n d e ∘ pair) ⁻¹' Ici ((ell n d e ∘ pair) (x 0))) ∩ closedBall x' R := by
    ext y
    constructor
    · rintro ⟨⟨hy, hc⟩, hR⟩
      refine ⟨⟨⟨⟨hy.1.le, hy.2.le⟩, ?_⟩, hc⟩, hR⟩
      simp only [mem_iInter]; exact fun i r hi => hd y hR (hUD hy) hc i r hi
    · rintro ⟨⟨hy, hc⟩, hR⟩
      have hD : pair y ∈ Dom d := ⟨hy.1.1, hy.1.2, hCpos y hy⟩
      have h1 : 0 < y 0 := lt_of_le_of_ne hy.1.1 fun h => absurd (hstart _ hD (.inl h.symm)) (not_lt.2 hc)
      have h2 : 0 < y 1 := lt_of_le_of_ne hy.1.2 fun h => absurd (hstart _ hD (.inr h.symm)) (not_lt.2 hc)
      exact ⟨⟨⟨h1, h2⟩, hc⟩, hR⟩
  rw [e1]
  exact (hcont.preimage_isClosed_of_isClosed hCc isClosed_Ici).inter isClosed_closedBall

end Clocks

end Surpyval.EquivalenceClimb

#print axioms Surpyval.EquivalenceClimb.service_climb_arrives
#print axioms Surpyval.EquivalenceClimb.two_clocks_climb_arrives
