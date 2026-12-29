import SurpyvalProofs.CountingPeaksAnyLaw
import SurpyvalProofs.CountingPeaksTable
import SurpyvalProofs.CountingPeaksSlopes
import SurpyvalProofs.SolvedManyPeaksGumbel

/-!
# No limit to the number of peaks, for the Normal, the Gumbel and the GumbelLEV

**Theorem 8** of `docs/proofs/counting_peaks.rst` for the families for which (H) holds. On the strips of `CountingPeaksAnyLaw.lean` the ridge runs all the way, is analytic and not level, so the highest point of each is a peak (Theorem 1 (d), `level_or_peaks`).

* `many_peaks_member`: for every `K` there are data with `K` peaks, in the parameters `(a, b)` of `Law`;
* `many_peaks_line`: the same for SurPyval's Normal, Gumbel and GumbelLEV, in `(mu, sigma)`;
* `many_peaks_lognormal`: and for its LogNormal, with rows of ages. For the Weibull it is `many_peaks` (`ManyPeaks.lean`).
* `strips_logistic`, `strips_loglogistic`: the strips for SurPyval's Logistic and LogLogistic.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CountingPeaksManyLaws

open TruncatedDefinitions TruncatedPackage TruncatedTilt CountingPeaksAnyLaw CountingPeaksRows CountingPeaksLine CountingPeaksKinds CountingPeaksTable CountingPeaksSlopes SolvedManyPeaksBend SolvedManyPeaksGumbel

/-! ## The laws are analytic -/

lemma area_analytic : AnalyticOnNhd ℝ area univ := by
  have hd : Differentiable ℂ fun z : ℂ => Complex.exp (-(z ^ 2) / 2) := by fun_prop
  obtain ⟨g, hg⟩ : Complex.IsExactOn (fun z : ℂ => Complex.exp (-(z ^ 2) / 2)) univ :=
    Complex.IsConservativeOn.isExactOn_univ hd.continuous hd.differentiableOn.isConservativeOn
  have hg' : Differentiable ℂ g := fun z => (hg z (mem_univ z)).differentiableAt
  have an : ∀ x : ℝ, AnalyticAt ℝ (fun x : ℝ => (g x).re) x := fun x => by
    have h1 : AnalyticAt ℝ g (x : ℂ) := (hg'.analyticAt (x : ℂ)).restrictScalars
    have h2 : AnalyticAt ℝ (fun x : ℝ => (x : ℂ)) x := Complex.ofRealCLM.analyticAt x
    exact (Complex.reCLM.analyticAt _).comp (AnalyticAt.comp (g := g) (f := fun x : ℝ => (x : ℂ)) h1 h2)
  have dg : ∀ x : ℝ, HasDerivAt (fun x : ℝ => (g x).re) (bell x) x := fun x => by
    have h := (hg (x : ℂ) (mem_univ _)).real_of_complex
    refine h.congr_deriv ?_
    have : Complex.exp (-((x : ℂ) ^ 2) / 2) = ((exp (-(x ^ 2) / 2) : ℝ) : ℂ) := by push_cast; rfl
    show (Complex.exp (-((x : ℂ) ^ 2) / 2)).re = _
    rw [this, Complex.ofReal_re]; rfl
  have const : ∀ x, area x - (g x).re = area 0 - (g (0:ℝ)).re := fun x =>
    is_const_of_deriv_eq_zero (f := fun x : ℝ => area x - (g x).re) (fun x => ((hasDeriv_area x).sub (dg x)).differentiableAt) (fun x => ((hasDeriv_area x).sub (dg x)).deriv.trans (sub_self _)) x 0
  intro x _
  refine ((an x).add (analyticAt_const (v := area 0 - (g (0:ℝ)).re))).congr ?_
  filter_upwards with y; simp only [Pi.add_apply]; linarith [const y]

/-- The laws of the page for which (H) holds. -/
def Curved (L : Law) : Prop := L = normal ∨ L = smallest ∨ L = largest

lemma law_analytic {L : Law} (hL : Curved L) : AnalyticOnNhd ℝ L.F univ := by
  rcases hL with rfl | rfl | rfl
  · exact fun x _ => (area_analytic x (mem_univ x)).div analyticAt_const allArea_pos.ne'
  · intro x _; simp only [smallest]; fun_prop
  · intro x _; simp only [largest]; fun_prop

/-! ## The likelihood bends down where its slope is 0 -/

/-- The data of `CountingPeaksAnyLaw.lean` have a row whose range is in a window with two ends. -/
lemma not_free_row {N K : ℕ} {t : ℝ} (i : Fin K) {S φ : ℝ → ℝ} (hS : Continuous S) : ¬(toStat S (anyRows N K t (some i, true))).Free φ := by
  rintro ⟨E, h1, -, h2⟩
  have e : S '' stretch ((0:ℝ) : EReal) ((t ^ (2 * (i : ℕ)) : ℝ) : EReal) = E := by
    simp only [toStat, anyRows] at h1; exact Known.range.inj h1
  obtain ⟨m, hm⟩ := (isCompact_Icc (a := (0:ℝ)) (b := t ^ (2 * (i : ℕ)))).image hS |>.isBounded |>.exists_norm_le
  have small : ∀ x ∈ E, |x| ≤ m := fun x hx => by
    rw [← e] at hx
    obtain ⟨y, hy, rfl⟩ := hx
    exact hm _ ⟨y, ⟨(EReal.coe_lt_coe_iff.mp hy.1).le, (EReal.coe_lt_coe_iff.mp hy.2).le⟩, rfl⟩
  rcases h2 with ⟨q, rfl⟩ | ⟨q, rfl⟩
  · have := small (min (q - 1) (-m - 1)) (by rw [mem_Iio]; linarith [min_le_left (q - 1) (-m - 1)])
    linarith [(abs_le.mp this).1, min_le_right (q - 1) (-m - 1)]
  · have := small (max (q + 1) (m + 1)) (by rw [mem_Ioi]; linarith [le_max_left (q + 1) (m + 1)])
    linarith [(abs_le.mp this).2, le_max_right (q + 1) (m + 1)]

/-- At every `a` the log-likelihood has two slopes in `b`, and where the first is 0 the second is below 0. -/
lemma member_bends {L : Law} (hL : Curved L) {N K : ℕ} {t : ℝ} (hN : 0 < N) (ht : 0 < t) (i : Fin K) {a : ℝ} (ha : 0 < a) :
    ∃ g₁ g₂ : ℝ → ℝ, ∀ b, HasDerivAt (fun b => L.lik (anyRows N K t) a b) (g₁ b) b ∧ HasDerivAt g₁ (g₂ b) b ∧ (g₁ b = 0 → g₂ b < 0) := by
  have hD : ∀ j, (anyRows N K t j).Legal ∧ Says (anyRows N K t j) := fun j => by
    obtain ⟨h1, h2, -⟩ := anyRows_fine (K := K) hN ht j
    exact ⟨h1, h2⟩
  have key : ∀ {S S' w φ η η' η'' Z : ℝ → ℝ} {H : Set ℝ} (_ : OnScale S S' w φ) (_ : IsOpen H) (_ : SurjOn η univ H) (_ : ∀ b, η b ∈ H) (_ : ∀ b, HasDerivAt η (η' b) b) (_ : ∀ b, HasDerivAt η' (η'' b) b) (_ : ∀ b, η' b ≠ 0) (_ : ∀ b, 0 < Z b)
      (_ : ∀ b y, L.dens a b y = Z b * exp (w y + η b * S y)), ∃ g₁ g₂ : ℝ → ℝ, ∀ b, HasDerivAt (fun b => L.lik (anyRows N K t) a b) (g₁ b) b ∧ HasDerivAt g₁ (g₂ b) b ∧ (g₁ b = 0 → g₂ b < 0) := by
    intro S S' w φ η η' η'' Z H hS oH surj inH d1 d2 ne hZ e
    set R := Finset.univ.toList.map (anyRows N K t)
    have hr := list_rows hD
    obtain ⟨c, hc⟩ := hS.lik_eq R
    have fam : Family (range S) φ H := hS.family oH fun x hx => by obtain ⟨b, -, rfl⟩ := surj hx; exact member_int ha (hZ b) (e b)
    obtain ⟨f₁, f₂, hf⟩ := lik_slopes fam (R.map (toStat S)) fun row hm => by obtain ⟨r, h1, rfl⟩ := List.mem_map.mp hm; exact toStat_legal hS (hr r h1).1 (hr r h1).2
    have free : ∃ row ∈ R.map (toStat S), ¬row.Free φ := ⟨_, List.mem_map_of_mem (List.mem_map_of_mem (Finset.mem_toList.mpr (Finset.mem_univ (some i, true)))), not_free_row i hS.cont⟩
    have same : (fun b => L.lik (anyRows N K t) a b) = fun b => statLik φ (R.map (toStat S)) (η b) + c := by
      funext b
      rw [← hc, ← sum_list]
      exact Finset.sum_congr rfl fun j _ => member_add ha (hZ b) (e b) (hD j).1
    refine ⟨fun b => f₁ (η b) * η' b, fun b => f₂ (η b) * η' b * η' b + f₁ (η b) * η'' b, fun b => ?_⟩
    obtain ⟨x1, x2, -, x4⟩ := hf (η b) (inH b)
    refine ⟨?_, ?_, fun z => ?_⟩
    · rw [same]; exact (HasDerivAt.comp (h₂ := statLik φ (R.map (toStat S))) b x1 (d1 b)).add_const c
    · exact (HasDerivAt.comp (h₂ := f₁) b x2 (d1 b)).mul (d2 b)
    · have z : f₁ (η b) = 0 := (mul_eq_zero.mp z).resolve_right (ne b)
      show f₂ (η b) * η' b * η' b + f₁ (η b) * η'' b < 0
      rw [z, zero_mul, add_zero, mul_assoc]
      exact mul_neg_of_neg_of_pos (x4 free) (mul_self_pos.mpr (ne b))
  rcases hL with rfl | rfl | rfl
  · have sq : ConcaveOn ℝ univ fun y : ℝ => -(a ^ 2 / 2 * y ^ 2) := ((Even.convexOn_pow (n := 2) (by norm_num)).smul (show 0 ≤ a ^ 2 / 2 by positivity)).neg
    refine key (H := univ) (η := fun b => -(a * b)) (η' := fun _ => -a) (η'' := fun _ => 0) (Z := fun b => a * exp (-b ^ 2 / 2) / allArea) (scale_id sq) isOpen_univ (fun x _ => ⟨-(x / a), mem_univ _, by simp only; field_simp⟩) (fun _ => mem_univ _)
      (fun b => (((hasDerivAt_id b).const_mul a).neg).congr_deriv (by simp)) (fun b => hasDerivAt_const b _) (fun _ => neg_ne_zero.mpr ha.ne') (fun b => by have := allArea_pos; positivity) fun b y => ?_
    simp only [Law.dens, normal, bell]
    rw [mul_div_assoc', mul_div_right_comm, mul_div_right_comm, mul_assoc, ← exp_add]; congr 2; ring
  · refine key (H := Ioi 0) (η := exp) (η' := exp) (η'' := exp) (Z := fun b => a * exp b) (scale_exp (c := a) (m := 0) ha.ne' le_rfl) isOpen_Ioi (fun x hx => ⟨log x, mem_univ _, exp_log hx⟩) (fun b => exp_pos b)
      (fun b => Real.hasDerivAt_exp b) (fun b => Real.hasDerivAt_exp b) (fun b => (exp_pos b).ne') (fun b => by positivity) fun b y => ?_
    simp only [Law.dens, smallest]
    rw [mul_assoc, ← exp_add, ← exp_add, exp_add (a * y) b]; congr 2; ring
  · have d : ∀ b : ℝ, HasDerivAt (fun b => exp (-b)) (-exp (-b)) b := fun b => by simpa using (hasDerivAt_neg b).exp
    refine key (H := Ioi 0) (η := fun b => exp (-b)) (η' := fun b => -exp (-b)) (η'' := fun b => exp (-b)) (Z := fun b => a * exp (-b)) (scale_exp (c := -a) (m := 0) (neg_ne_zero.mpr ha.ne') le_rfl) isOpen_Ioi
      (fun x hx => ⟨-log x, mem_univ _, by simp only [neg_neg]; exact exp_log hx⟩) (fun b => exp_pos _) d (fun b => ((d b).neg).congr_deriv (neg_neg _)) (fun b => neg_ne_zero.mpr (exp_pos _).ne') (fun b => by positivity) fun b y => ?_
    simp only [Law.dens, largest]
    rw [mul_assoc, ← exp_add, ← exp_add, neg_add, exp_add (-(a * y)) (-b)]; congr 2; ring_nf

/-! ## The peaks -/

lemma lik_analytic {L : Law} (hL : Curved L) {N K : ℕ} {t : ℝ} (ht : 0 < t) : AnalyticOnNhd ℝ (both (L.lik (anyRows N K t))) (Ioi 0 ×ˢ univ) := by
  intro q hq
  have e : both (L.lik (anyRows N K t)) = fun q => N * loose L q.2 + windows L K t q.1 q.2 := by funext q; exact lik_rows L N K t q.1 q.2
  rw [e]
  have F : ∀ {f : ℝ × ℝ → ℝ}, AnalyticAt ℝ f q → AnalyticAt ℝ (fun q => L.F (f q)) q := fun {f} hf => AnalyticAt.comp (g := L.F) (law_analytic hL (f q) (mem_univ _)) hf
  have f1 := F (analyticAt_fst (p := q)); have f2 := F (analyticAt_snd (p := q))
  have lg : ∀ {g : ℝ × ℝ → ℝ}, AnalyticAt ℝ g q → 0 < g q → AnalyticAt ℝ (fun q => log (g q)) q := fun {g} h h0 => AnalyticAt.comp (g := log) (f := g) (AnalyticAt.log (f := fun z : ℝ => z) (x := g q) analyticAt_id h0) h
  have a1 : AnalyticAt ℝ (fun q : ℝ × ℝ => loose L q.2) q := by
    unfold loose
    exact (lg f2 (L.F_pos _)).add (analyticAt_const.mul (lg (g := fun q => 1 - L.F q.2) (analyticAt_const.sub f2) (sub_pos.mpr (L.F_lt_one _))))
  have a2 : AnalyticAt ℝ (fun q : ℝ × ℝ => windows L K t q.1 q.2) q := by
    unfold windows
    refine Finset.analyticAt_fun_sum _ fun j _ => ?_
    have x0 : 0 < q.1 * t ^ (2 * j) := mul_pos hq.1 (by positivity)
    obtain ⟨g1, g2, g3⟩ := gaps L x0 q.2
    have x1 : AnalyticAt ℝ (fun q : ℝ × ℝ => q.1 * t ^ (2 * j)) q := analyticAt_fst.mul analyticAt_const
    have lo := F (analyticAt_snd.sub x1); have hi := F (analyticAt_snd.add x1)
    unfold shut
    exact ((lg (g := fun q => L.F q.2 - L.F (q.2 - q.1 * t ^ (2 * j))) (f2.sub lo) g1).add (analyticAt_const.mul (lg (g := fun q => L.F (q.2 + q.1 * t ^ (2 * j)) - L.F q.2) (hi.sub f2) g2))).sub
      (analyticAt_const.mul (lg (g := fun q => L.F (q.2 + q.1 * t ^ (2 * j)) - L.F (q.2 - q.1 * t ^ (2 * j))) (hi.sub lo) g3))
  exact (analyticAt_const.mul a1).add a2

/-- **Theorem 8** of counting_peaks.rst for the laws of the Normal, the Gumbel and the GumbelLEV: for every `K` there are data with `K` peaks at least. -/
theorem many_peaks_member {L : Law} (hL : Curved L) (K : ℕ) : ∃ (N : ℕ) (t : ℝ), 0 < N ∧ 0 < t ∧ ∃ p : Fin K → ℝ × ℝ, Function.Injective p ∧ ∀ j, IsPeakOf (both (L.lik (anyRows N K t))) (Ioi 0 ×ˢ univ) (p j) := by
  obtain ⟨N, t, hN, ht, e₀, e₁, p, apart, hp⟩ := strips_any_law L K
  have hD : ∀ j, (anyRows N K t j).Legal ∧ Says (anyRows N K t j) := fun j => by
    obtain ⟨h1, h2, -⟩ := anyRows_fine (K := K) hN ht j
    exact ⟨h1, h2⟩
  set ℓ := L.lik (anyRows N K t) with hℓ
  have ridge : HasRidge ℓ (Ioi 0) univ := fun a ha => member_oneWay hL hD ha
  have an := lik_analytic hL (N := N) (K := K) ht
  have cont : ContinuousOn (both ℓ) (Ioi 0 ×ˢ univ) := an.continuousOn
  have hN' : (0:ℝ) < N := Nat.cast_pos.mpr hN
  -- a value that is highest at its `a` is on the ridge
  have on : ∀ a b, 0 < a → (∀ b', ℓ a b' ≤ ℓ a b) → a ∈ ridgeSet ℓ (Ioi 0) univ ∧ curve ℓ univ a = ℓ a b := fun a b ha top => by
    have rf : ∃ b, RisesFalls (ℓ a) univ b := by
      rcases ridge a ha with h | h | h
      · exact h
      · exact absurd (h (mem_univ b) (mem_univ (b + 1)) (by linarith)) (not_lt.mpr (top _))
      · exact absurd (h (mem_univ (b - 1)) (mem_univ b) (by linarith)) (not_lt.mpr (top _))
    exact ⟨⟨ha, rf⟩, le_antisymm (top _) ((ridge_spec rf).le (mem_univ b))⟩
  -- the ridge runs all the way
  have all : ∀ a, 0 < a → ∃ b, ∀ b', ℓ a b' ≤ ℓ a b := fun a ha => by
    have below : ∀ b, ℓ a b ≤ N * loose L b := fun b => by rw [hℓ, lik_rows]; linarith [windows_nonpos (L := L) K ht ha b]
    obtain ⟨R, hR⟩ := loose_ends (L := L) (ℓ a 0 / N)
    have cb : Continuous (ℓ a) := continuous_iff_continuousAt.mpr fun b => ContinuousAt.comp (g := both ℓ) (f := fun b : ℝ => (a, b)) (x := b) (cont.continuousAt ((isOpen_Ioi.prod isOpen_univ).mem_nhds ⟨ha, mem_univ b⟩)) (by fun_prop)
    have out : ∀ b, R < |b| → ℓ a b < ℓ a 0 := fun b hb => by
      have := mul_lt_mul_of_pos_left (hR b hb) hN'
      rw [mul_div_cancel₀ _ hN'.ne'] at this
      exact (below b).trans_lt this
    have in0 : (0:ℝ) ∈ Icc (-R) R := abs_le.mp (by by_contra hc; exact lt_irrefl _ (out 0 (not_le.mp hc)))
    obtain ⟨b, -, hb⟩ := isCompact_Icc.exists_isMaxOn ⟨0, in0⟩ cb.continuousOn
    refine ⟨b, fun b' => ?_⟩
    by_cases h : |b'| ≤ R
    · exact hb (abs_le.mp h)
    · exact (out b' (not_le.mp h)).le.trans (hb in0)
  have whole : ∀ a, 0 < a → a ∈ ridgeSet ℓ (Ioi 0) univ := fun a ha => by obtain ⟨b, hb⟩ := all a ha; exact (on a b ha hb).1
  refine ⟨N, t, hN, ht, p, fun i j hij => ?_, fun j => ?_⟩
  · rcases lt_trichotomy i j with h | h | h
    · have := (hp i).2.2.1; have := (hp j).2.1; rw [hij] at *; linarith [apart i j h]
    · exact h
    · have := (hp j).2.2.1; have := (hp i).2.1; rw [hij] at *; linarith [apart j i h]
  · obtain ⟨u0, u1, u2, top, edge⟩ := hp j
    have a0 := u0.trans u1
    have hbend : ∀ q ∈ Ioi (0:ℝ) ×ˢ (univ : Set ℝ), inRate (both ℓ) q = 0 → inRate (inRate (both ℓ)) q < 0 := fun q hq z => by
      obtain ⟨g₁, g₂, hg⟩ := member_bends hL hN ht j hq.1
      have oO : IsOpen (Ioi (0:ℝ) ×ˢ (univ : Set ℝ)) := isOpen_Ioi.prod isOpen_univ
      have s2 : ContDiffOn ℝ ((1:ℕ) + 1) (both ℓ) (Ioi 0 ×ˢ univ) := an.contDiffOn_of_completeSpace
      have e1 : ∀ b, inRate (both ℓ) (q.1, b) = g₁ b := fun b => (hasDeriv_inRate oO (s2.of_le (by norm_num)) (show (q.1, b) ∈ Ioi (0:ℝ) ×ˢ (univ : Set ℝ) from ⟨hq.1, mem_univ _⟩)).unique (hg b).1
      have e2 : inRate (inRate (both ℓ)) (q.1, q.2) = g₂ q.2 := by
        have h := hasDeriv_inRate oO (inRate_smooth oO s2) (show (q.1, q.2) ∈ Ioi (0:ℝ) ×ˢ (univ : Set ℝ) from hq)
        refine h.unique ((hg q.2).2.1.congr_of_eventuallyEq (Eventually.of_forall e1))
      rw [show q = (q.1, q.2) from rfl] at z ⊢
      rw [e2]; exact (hg q.2).2.2 ((e1 q.2).symm.trans z)
    have istop : IsTopOf (both ℓ) (Ioi 0 ×ˢ univ) ((p j).1, (p j).2) := by
      refine ⟨⟨a0, mem_univ _⟩, ?_⟩
      have nb : ∀ᶠ q : ℝ × ℝ in 𝓝 ((p j).1, (p j).2), e₀ j < q.1 ∧ q.1 < e₁ j := ((continuous_fst.tendsto ((p j).1, (p j).2)).eventually (lt_mem_nhds u1)).and ((continuous_fst.tendsto ((p j).1, (p j).2)).eventually (gt_mem_nhds u2))
      filter_upwards [nb] with q hq _ using top q.1 ⟨hq.1.le, hq.2.le⟩ q.2
    rcases level_or_peaks isOpen_Ioi isOpen_univ an ridge hbend (S := Ioo (e₀ j) (e₁ j)) isPreconnected_Ioo (fun a ha => whole a (u0.trans ha.1)) with ⟨c, hc⟩ | ⟨-, h⟩
    · -- level: then as high at the edge
      exfalso
      have cp : c = ℓ (p j).1 (p j).2 := by rw [← hc _ ⟨u1, u2⟩]; exact (on _ _ a0 fun b' => top _ ⟨u1.le, u2.le⟩ b').2
      have cc := (ridge_continuous isOpen_Ioi isOpen_univ cont ridge).2.2.continuousAt ((ridge_continuous isOpen_Ioi isOpen_univ cont ridge).1.mem_nhds (whole _ u0))
      have lim : Tendsto (curve ℓ univ) (𝓝[>] (e₀ j)) (𝓝 c) := by
        refine (tendsto_const_nhds (x := c)).congr' ?_
        filter_upwards [Ioo_mem_nhdsGT (u1.trans u2)] with a ha using (hc a ha).symm
      have eq := tendsto_nhds_unique (cc.tendsto.mono_left nhdsWithin_le_nhds) lim
      obtain ⟨b, hb⟩ := all _ u0
      have := (edge b).1
      rw [← (on _ b u0 hb).2, eq, cp] at this
      exact lt_irrefl _ this
    · exact h _ _ ⟨u1, u2⟩ istop

/-! ## In SurPyval's parameters -/

/-- The mean (the place) and the spread against `(a, b)`: `a = 1 / sigma`, `b = -mu / sigma`. -/
noncomputable def placeOf : OpenPartialHomeomorph (ℝ × ℝ) (ℝ × ℝ) where
  toFun q := (1 / q.2, -q.1 / q.2)
  invFun p := (-p.2 / p.1, 1 / p.1)
  source := univ ×ˢ Ioi 0
  target := Ioi 0 ×ˢ univ
  map_source' := fun q hq => ⟨show 0 < 1 / q.2 from one_div_pos.mpr hq.2, mem_univ _⟩
  map_target' := fun p hp => ⟨mem_univ _, show 0 < 1 / p.1 from one_div_pos.mpr hp.1⟩
  left_inv' := fun q hq => by
    have h2 : q.2 ≠ 0 := ne_of_gt hq.2
    refine Prod.ext ?_ ?_ <;> simp only <;> field_simp
  right_inv' := fun p hp => by
    have h1 : p.1 ≠ 0 := ne_of_gt hp.1
    refine Prod.ext ?_ ?_ <;> simp only <;> field_simp
  open_source := isOpen_univ.prod isOpen_Ioi
  open_target := isOpen_Ioi.prod isOpen_univ
  continuousOn_toFun := fun q hq => ((continuousAt_const.div continuousAt_snd (ne_of_gt hq.2)).prodMk (continuousAt_fst.neg.div continuousAt_snd (ne_of_gt hq.2))).continuousWithinAt
  continuousOn_invFun := fun p hp => ((continuousAt_snd.neg.div continuousAt_fst (ne_of_gt hp.1)).prodMk (continuousAt_const.div continuousAt_fst (ne_of_gt hp.1))).continuousWithinAt

/-- A log-likelihood in `(mu, sigma)` that is one in `(a, b)`, but for a number, has the same peaks. -/
lemma peaks_moved {f : ℝ × ℝ → ℝ} {g : ℝ → ℝ → ℝ} {C : ℝ} (e : ∀ mu sigma, 0 < sigma → g mu sigma = f (1 / sigma, -mu / sigma) - C) {K : ℕ} {p : Fin K → ℝ × ℝ} (inj : Function.Injective p) (hp : ∀ j, IsPeakOf f (Ioi 0 ×ˢ univ) (p j)) :
    ∃ P : Finset (ℝ × ℝ), P.card = K ∧ ∀ q ∈ P, IsLinePeak g q.1 q.2 := by
  refine ⟨Finset.univ.image fun j => placeOf.symm (p j), ?_, fun q hq => ?_⟩
  · rw [Finset.card_image_of_injective _ fun i j h => inj (placeOf.symm.injOn (hp i).1 (hp j).1 h)]; simp
  · obtain ⟨j, -, rfl⟩ := Finset.mem_image.mp hq
    have m := placeOf.map_target (hp j).1
    have h := (GeneralBest.isPeakOf_comp (f := f) placeOf m).mpr (by rw [placeOf.right_inv (hp j).1]; exact hp j)
    set q := placeOf.symm (p j)
    refine ⟨m.2, ?_⟩
    filter_upwards [h.2, (isOpen_univ.prod isOpen_Ioi).mem_nhds m] with y hy my hne
    have h1 := hy my hne
    have h1 : f (1 / y.2, -y.1 / y.2) < f (1 / q.2, -q.1 / q.2) := h1
    rw [e _ _ my.2, e _ _ m.2]; linarith

/-- Whole numbers of units looked at once, at the place 0: each row is found failed by it, or still running, in a window that is open or shut at both ends. -/
def LookedOnce {ι : Type*} (D : ι → LineRow) : Prop := ∀ j, (D j).Legal ∧ (D j).Says ∧ (∃ n : ℕ, (D j).n = n) ∧ ((D j).stops = (0 : ℝ) ∧ (D j).starts = (D j).l ∨ (D j).starts = (0 : ℝ) ∧ (D j).stops = (D j).r)

/-- **Theorem 8** of counting_peaks.rst for SurPyval's Normal, Gumbel and GumbelLEV: for every `K` there are data on which each has at least `K` peaks. -/
theorem many_peaks_line (K : ℕ) : (∃ (ι : Type) (_ : Fintype ι) (D : ι → LineRow), LookedOnce D ∧ ∃ P : Finset (ℝ × ℝ), P.card = K ∧ ∀ q ∈ P, IsLinePeak (fun mu sigma => lineLikOf (normalFF mu sigma) (normalDF mu sigma) D) q.1 q.2) ∧
    (∃ (ι : Type) (_ : Fintype ι) (D : ι → LineRow), LookedOnce D ∧ ∃ P : Finset (ℝ × ℝ), P.card = K ∧ ∀ q ∈ P, IsLinePeak (gumbelLik D) q.1 q.2) ∧
    ∃ (ι : Type) (_ : Fintype ι) (D : ι → LineRow), LookedOnce D ∧ ∃ P : Finset (ℝ × ℝ), P.card = K ∧ ∀ q ∈ P, IsLinePeak (gumbelLevLik D) q.1 q.2 := by
  refine ⟨?_, ?_, ?_⟩
  · obtain ⟨N, t, hN, ht, p, inj, hp⟩ := many_peaks_member (Or.inl rfl) K
    exact ⟨_, inferInstance, anyRows N K t, anyRows_fine hN ht, peaks_moved (C := 0) (fun mu sigma hs => by rw [sub_zero]; exact (lineLik_eq hs mu _).1) inj hp⟩
  · obtain ⟨N, t, hN, ht, p, inj, hp⟩ := many_peaks_member (Or.inr (Or.inl rfl)) K
    exact ⟨_, inferInstance, anyRows N K t, anyRows_fine hN ht, peaks_moved (C := 0) (fun mu sigma hs => by rw [sub_zero]; exact (lineLik_eq hs mu _).2.2.1) inj hp⟩
  · obtain ⟨N, t, hN, ht, p, inj, hp⟩ := many_peaks_member (Or.inr (Or.inr rfl)) K
    exact ⟨_, inferInstance, anyRows N K t, anyRows_fine hN ht, peaks_moved (C := 0) (fun mu sigma hs => by rw [sub_zero]; exact (lineLik_eq hs mu _).2.2.2) inj hp⟩

/-- The rows as ages: the place 0 is the age 1. -/
noncomputable def ageAny (N K : ℕ) (t : ℝ) (j : Option (Fin K) × Bool) : Row := expRow (anyRows N K t j)

lemma ageAny_fine {N K : ℕ} {t : ℝ} (hN : 0 < N) (ht : 0 < t) : (∀ j, (ageAny N K t j).Legal) ∧ (fun j => (ageAny N K t j).onLog) = anyRows N K t :=
  ⟨fun j => (expRow_spec (anyRows_fine hN ht j).1).1, funext fun j => (expRow_spec (anyRows_fine hN ht j).1).2⟩

/-- **Theorem 8** for SurPyval's LogNormal, with rows of ages. -/
theorem many_peaks_lognormal (K : ℕ) : ∃ (ι : Type) (_ : Fintype ι) (D : ι → Row), (∀ j, (D j).Legal) ∧ LookedOnce (fun j => (D j).onLog) ∧
    ∃ P : Finset (ℝ × ℝ), P.card = K ∧ ∀ q ∈ P, IsLinePeak (fun mu sigma => ageLik (lognormalFF mu sigma) (lognormalDF mu sigma) D) q.1 q.2 := by
  obtain ⟨N, t, hN, ht, p, inj, hp⟩ := many_peaks_member (Or.inl rfl) K
  obtain ⟨leg, same⟩ := ageAny_fine (K := K) hN ht
  refine ⟨_, inferInstance, ageAny N K t, leg, by rw [same]; exact anyRows_fine hN ht, peaks_moved (C := ∑ j, (ageAny N K t j).logAge) (fun mu sigma hs => ?_) inj hp⟩
  rw [lognormal_ageLik hs leg, same]; rfl

/-- **Theorem 8** for SurPyval's Logistic, in `(mu, sigma)`: `K` stretches of the spread that do not meet, on each a member as likely as any there, and more than all at the two spreads that end it. -/
theorem strips_logistic (K : ℕ) : ∃ (ι : Type) (_ : Fintype ι) (D : ι → LineRow), LookedOnce D ∧ ∃ (s₀ s₁ mu sigma : Fin K → ℝ), (∀ i j, i < j → s₁ j ≤ s₀ i) ∧ ∀ j, 0 < s₀ j ∧ s₀ j < sigma j ∧ sigma j < s₁ j ∧
    (∀ s ∈ Icc (s₀ j) (s₁ j), ∀ m, lineLikOf (logisticFF m s) (logisticDF m s) D ≤ lineLikOf (logisticFF (mu j) (sigma j)) (logisticDF (mu j) (sigma j)) D) ∧
      ∀ m, lineLikOf (logisticFF m (s₀ j)) (logisticDF m (s₀ j)) D < lineLikOf (logisticFF (mu j) (sigma j)) (logisticDF (mu j) (sigma j)) D ∧ lineLikOf (logisticFF m (s₁ j)) (logisticDF m (s₁ j)) D < lineLikOf (logisticFF (mu j) (sigma j)) (logisticDF (mu j) (sigma j)) D := by
  obtain ⟨N, t, hN, ht, e₀, e₁, p, apart, hp⟩ := strips_any_law logistic K
  have eq : ∀ m s, 0 < s → lineLikOf (logisticFF m s) (logisticDF m s) (anyRows N K t) = logistic.lik (anyRows N K t) (1 / s) (-m / s) := fun m s hs => (lineLik_eq hs m _).2.1
  refine ⟨_, inferInstance, anyRows N K t, anyRows_fine hN ht, fun j => 1 / e₁ j, fun j => 1 / e₀ j, fun j => -(p j).2 / (p j).1, fun j => 1 / (p j).1, fun i j hij => ?_, fun j => ?_⟩
  · have := (hp i).1; have := (hp i).2.1.trans (hp i).2.2.1
    exact one_div_le_one_div_of_le (by linarith) (apart i j hij)
  · obtain ⟨u0, u1, u2, top, edge⟩ := hp j
    have a0 := u0.trans u1
    have best : lineLikOf (logisticFF (-(p j).2 / (p j).1) (1 / (p j).1)) (logisticDF (-(p j).2 / (p j).1) (1 / (p j).1)) (anyRows N K t) = logistic.lik (anyRows N K t) (p j).1 (p j).2 := by
      rw [eq _ _ (one_div_pos.mpr a0)]; congr 1 <;> field_simp
    refine ⟨one_div_pos.mpr (a0.trans u2), one_div_lt_one_div_of_lt a0 u2, one_div_lt_one_div_of_lt u0 u1, fun s hs m => ?_, fun m => ⟨?_, ?_⟩⟩
    · have s0 : 0 < s := (one_div_pos.mpr (a0.trans u2)).trans_le hs.1
      rw [best, eq _ _ s0]
      exact top _ ⟨by rw [le_div_iff₀ s0]; have := hs.2; rw [le_div_iff₀ u0] at this; linarith, by rw [div_le_iff₀ s0]; have := hs.1; rw [div_le_iff₀ (a0.trans u2)] at this; linarith⟩ _
    · rw [best, eq _ _ (one_div_pos.mpr (a0.trans u2)), one_div_one_div]; exact (edge _).2
    · rw [best, eq _ _ (one_div_pos.mpr u0), one_div_one_div]; exact (edge _).1

/-- **Theorem 8** for SurPyval's LogLogistic, with rows of ages: `K` stretches of the shape that do not meet, on each a member as likely as any there, and more than all at the two shapes that end it. -/
theorem strips_loglogistic (K : ℕ) : ∃ (ι : Type) (_ : Fintype ι) (D : ι → Row), (∀ j, (D j).Legal) ∧ LookedOnce (fun j => (D j).onLog) ∧ ∃ (e₀ e₁ alpha beta : Fin K → ℝ), (∀ i j, i < j → e₁ i ≤ e₀ j) ∧ ∀ j, 0 < alpha j ∧ 0 < e₀ j ∧ e₀ j < beta j ∧ beta j < e₁ j ∧
    (∀ b ∈ Icc (e₀ j) (e₁ j), ∀ a, 0 < a → ageLik (loglogisticFF a b) (loglogisticDF a b) D ≤ ageLik (loglogisticFF (alpha j) (beta j)) (loglogisticDF (alpha j) (beta j)) D) ∧
      ∀ a, 0 < a → ageLik (loglogisticFF a (e₀ j)) (loglogisticDF a (e₀ j)) D < ageLik (loglogisticFF (alpha j) (beta j)) (loglogisticDF (alpha j) (beta j)) D ∧ ageLik (loglogisticFF a (e₁ j)) (loglogisticDF a (e₁ j)) D < ageLik (loglogisticFF (alpha j) (beta j)) (loglogisticDF (alpha j) (beta j)) D := by
  obtain ⟨N, t, hN, ht, e₀, e₁, p, apart, hp⟩ := strips_any_law logistic K
  obtain ⟨leg, same⟩ := ageAny_fine (K := K) hN ht
  have eq : ∀ a b, 0 < a → 0 < b → ageLik (loglogisticFF a b) (loglogisticDF a b) (ageAny N K t) = logistic.lik (anyRows N K t) b (-(b * log a)) - ∑ j, (ageAny N K t j).logAge := fun a b ha hb => by rw [loglogistic_ageLik ha hb leg, same]
  refine ⟨_, inferInstance, ageAny N K t, leg, by rw [same]; exact anyRows_fine hN ht, e₀, e₁, fun j => exp (-(p j).2 / (p j).1), fun j => (p j).1, apart, fun j => ?_⟩
  obtain ⟨u0, u1, u2, top, edge⟩ := hp j
  have a0 := u0.trans u1
  have best : ageLik (loglogisticFF (exp (-(p j).2 / (p j).1)) (p j).1) (loglogisticDF (exp (-(p j).2 / (p j).1)) (p j).1) (ageAny N K t) = logistic.lik (anyRows N K t) (p j).1 (p j).2 - ∑ j, (ageAny N K t j).logAge := by
    rw [eq _ _ (exp_pos _) a0, log_exp]; congr 2; field_simp
  refine ⟨exp_pos _, u0, u1, u2, fun b hb a ha => ?_, fun a ha => ⟨?_, ?_⟩⟩
  · rw [best, eq a b ha (u0.trans_le hb.1)]; linarith [top b hb (-(b * log a))]
  · rw [best, eq a _ ha u0]; linarith [(edge (-(e₀ j * log a))).1]
  · rw [best, eq a _ ha (a0.trans u2)]; linarith [(edge (-(e₁ j * log a))).2]

end Surpyval.CountingPeaksManyLaws

#print axioms Surpyval.CountingPeaksManyLaws.many_peaks_member
#print axioms Surpyval.CountingPeaksManyLaws.many_peaks_line
#print axioms Surpyval.CountingPeaksManyLaws.many_peaks_lognormal
#print axioms Surpyval.CountingPeaksManyLaws.strips_logistic
#print axioms Surpyval.CountingPeaksManyLaws.strips_loglogistic
