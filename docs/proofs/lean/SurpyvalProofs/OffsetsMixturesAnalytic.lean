import SurpyvalProofs.FirstPageMembers
import SurpyvalProofs.OffsetsMixturesHeld
import SurpyvalProofs.OffsetsMixturesProfile

/-!
# The best `(a, b)` is analytic in what moves the ages

For Theorem 7b of `docs/proofs/offsets_mixtures.rst`. Rows `i` are failures, units still running and units found failed by an age, at the
places `y i` on the line of a law `L`, with `z = b y - a`. If the law is analytic with a log density that bends down everywhere, and
the places are analytic in a number `s`, then the best `(a, b)` and the best log-likelihood are analytic in `s` (`best_analytic`): the
second derivative in `(a, b)` is not singular, and the implicit function theorem does the rest.
-/

open Set Filter Topology Real

namespace Surpyval.OffsetsMixturesAnalytic

set_option linter.unusedSectionVars false

open FirstPageLaw FirstPageRows OffsetsMixturesProfile

/-- What is known of the units of a row. -/
inductive Kind
  | failed | running | failedBy
  deriving DecidableEq

/-- The log of the density, of the chance to be running and of that to have failed, at `z`. -/
noncomputable def tee (L : Law) : Kind → ℝ → ℝ
  | .failed => L.h
  | .running => fun z => log (1 - L.F z)
  | .failedBy => fun z => log (L.F z)

/-- The slopes in `z`. -/
noncomputable def tee1 (L : Law) : Kind → ℝ → ℝ
  | .failed => L.h'
  | .running => fun z => -L.φ z / (1 - L.F z)
  | .failedBy => fun z => L.φ z / L.F z

/-- A law that is analytic, with a log density that bends down everywhere. -/
structure Smooth (L : Law) : Prop where
  h : ∀ z, AnalyticAt ℝ L.h z
  F : ∀ z, AnalyticAt ℝ L.F z
  bends : ∀ z, deriv L.h' z < 0

variable {L : Law}

lemma tee_slope (k : Kind) (z : ℝ) : HasDerivAt (tee L k) (tee1 L k z) z := by
  cases k with
  | failed => exact L.slope z
  | running => exact (((L.hasDeriv_F z).const_sub 1).log (sub_pos.mpr (L.F_lt_one z)).ne')
  | failedBy => exact (L.hasDeriv_F z).log (L.F_pos z).ne'

lemma h'_is : L.h' = deriv L.h := funext fun z => (L.slope z).deriv.symm

lemma tee_analytic (hs : Smooth L) (k : Kind) (z : ℝ) : AnalyticAt ℝ (tee L k) z := by
  cases k with
  | failed => exact hs.h z
  | running => exact (analyticAt_const.sub (hs.F z)).log (sub_pos.mpr (L.F_lt_one z))
  | failedBy => exact (hs.F z).log (L.F_pos z)

lemma tee1_analytic (hs : Smooth L) (k : Kind) (z : ℝ) : AnalyticAt ℝ (tee1 L k) z := by
  have : tee1 L k = deriv (tee L k) := funext fun z => (tee_slope k z).deriv.symm
  rw [this]; exact (tee_analytic hs k z).deriv

/-- Each of the three bends down. -/
lemma tee_bends (hs : Smooth L) (k : Kind) (z : ℝ) : deriv (tee1 L k) z < 0 := by
  have p := L.φ_pos z
  cases k with
  | failed => exact hs.bends z
  | running =>
    have q := sub_pos.mpr (L.F_lt_one z)
    have h : HasDerivAt (tee1 L .running) ((-(L.φ z * L.h' z) * (1 - L.F z) - -L.φ z * -L.φ z) / (1 - L.F z) ^ 2) z :=
      (L.hasDeriv_φ z).neg.div ((L.hasDeriv_F z).const_sub 1) q.ne'
    rw [h.deriv]
    refine div_neg_of_neg_of_pos ?_ (by positivity)
    have := mul_lt_mul_of_pos_left (L.rise_top z) p
    linarith
  | failedBy =>
    have q := L.F_pos z
    have h : HasDerivAt (tee1 L .failedBy) ((L.φ z * L.h' z * L.F z - L.φ z * L.φ z) / L.F z ^ 2) z :=
      (L.hasDeriv_φ z).div (L.hasDeriv_F z) q.ne'
    rw [h.deriv]
    refine div_neg_of_neg_of_pos ?_ (by positivity)
    have := mul_lt_mul_of_pos_left (L.rise_bot z) p
    linarith

variable {ι : Type*} [Fintype ι]

open Classical in
/-- The weight of a row's failures. -/
noncomputable def fails (kind : ι → Kind) (n : ι → ℝ) (i : ι) : ℝ := if kind i = .failed then n i else 0

/-- The log-likelihood at `p = (a, b)` for rows at the places `y`. -/
noncomputable def lik (L : Law) (kind : ι → Kind) (n y : ι → ℝ) (p : ℝ × ℝ) : ℝ :=
  ∑ i, (fails kind n i * log p.2 + n i * tee L (kind i) (p.2 * y i - p.1))

/-- Its slopes in `a` and in `b`. -/
noncomputable def grad (L : Law) (kind : ι → Kind) (n y : ι → ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  (∑ i, -(n i * tee1 L (kind i) (p.2 * y i - p.1)),
    ∑ i, (fails kind n i * p.2⁻¹ + n i * tee1 L (kind i) (p.2 * y i - p.1) * y i))

variable {kind : ι → Kind} {n y : ι → ℝ}

/-- The slope of the log-likelihood along a line. -/
lemma lik_line (p v : ℝ × ℝ) (hp : 0 < p.2) : HasDerivAt (fun t : ℝ => lik L kind n y (p + t • v))
    (v.1 * (grad L kind n y p).1 + v.2 * (grad L kind n y p).2) 0 := by
  have hb : HasDerivAt (fun t : ℝ => (p + t • v).2) v.2 0 := by simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const v.2).const_add p.2
  have ha : HasDerivAt (fun t : ℝ => (p + t • v).1) v.1 0 := by simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const v.1).const_add p.1
  have e0 : p + (0 : ℝ) • v = p := by simp
  have key := HasDerivAt.fun_sum (u := Finset.univ) (A := fun i (t : ℝ) => fails kind n i * log (p + t • v).2 + n i * tee L (kind i) ((p + t • v).2 * y i - (p + t • v).1))
    (A' := fun i => fails kind n i * (v.2 / p.2) + n i * (tee1 L (kind i) (p.2 * y i - p.1) * (v.2 * y i - v.1))) (x := 0) fun i _ => by
      have h1 := hb.log (by rw [e0]; exact hp.ne')
      have h2 := (tee_slope (L := L) (kind i) ((p + (0 : ℝ) • v).2 * y i - (p + (0 : ℝ) • v).1)).comp (0 : ℝ) ((hb.mul_const (y i)).sub ha)
      rw [e0] at h1 h2
      exact (h1.const_mul _).add (h2.const_mul _)
  refine key.congr_deriv ?_
  simp only [grad, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by rw [div_eq_mul_inv]; ring

/-- The slope of the slopes along a line. -/
lemma grad_line (hs : Smooth L) (p v : ℝ × ℝ) (hp : 0 < p.2) : HasDerivAt (fun t : ℝ => grad L kind n y (p + t • v))
    (∑ i, -(n i * (deriv (tee1 L (kind i)) (p.2 * y i - p.1) * (v.2 * y i - v.1))),
      ∑ i, (fails kind n i * (-v.2 / p.2 ^ 2) + n i * (deriv (tee1 L (kind i)) (p.2 * y i - p.1) * (v.2 * y i - v.1)) * y i)) 0 := by
  have hb : HasDerivAt (fun t : ℝ => (p + t • v).2) v.2 0 := by simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const v.2).const_add p.2
  have ha : HasDerivAt (fun t : ℝ => (p + t • v).1) v.1 0 := by simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const v.1).const_add p.1
  have e0 : p + (0 : ℝ) • v = p := by simp
  have h1 := hb.fun_inv (by rw [e0]; exact hp.ne')
  have h2 (i : ι) := (tee1_analytic hs (kind i) ((p + (0 : ℝ) • v).2 * y i - (p + (0 : ℝ) • v).1)).differentiableAt.hasDerivAt.comp (0 : ℝ) ((hb.mul_const (y i)).sub ha)
  rw [e0] at h1
  simp only [e0] at h2
  exact (HasDerivAt.fun_sum fun i _ => ((h2 i).const_mul (n i)).neg).prodMk
    (HasDerivAt.fun_sum fun i _ => (h1.const_mul (fails kind n i)).add (((h2 i).const_mul (n i)).mul_const (y i)))

/-- The slopes, with the places moving. -/
noncomputable def gradAt (L : Law) (kind : ι → Kind) (n : ι → ℝ) (Y : ι → ℝ → ℝ) (q : ℝ × (ℝ × ℝ)) : ℝ × ℝ := grad L kind n (fun i => Y i q.1) q.2

variable {Y : ι → ℝ → ℝ} {s : ℝ}

lemma place_analytic {i : ι} (hY : AnalyticAt ℝ (Y i) s) (p : ℝ × ℝ) : AnalyticAt ℝ (fun q : ℝ × (ℝ × ℝ) => q.2.2 * Y i q.1 - q.2.1) (s, p) := by
  have h1 : AnalyticAt ℝ (fun q : ℝ × (ℝ × ℝ) => Y i q.1) (s, p) := AnalyticAt.comp (g := Y i) (f := Prod.fst) hY analyticAt_fst
  have h2 : AnalyticAt ℝ (fun q : ℝ × (ℝ × ℝ) => q.2.2) (s, p) := analyticAt_snd.comp analyticAt_snd
  have h3 : AnalyticAt ℝ (fun q : ℝ × (ℝ × ℝ) => q.2.1) (s, p) := analyticAt_fst.comp analyticAt_snd
  exact (h2.mul h1).sub h3

lemma lik_analytic (hs : Smooth L) (hY : ∀ i, AnalyticAt ℝ (Y i) s) {p : ℝ × ℝ} (hp : 0 < p.2) :
    AnalyticAt ℝ (fun q : ℝ × (ℝ × ℝ) => lik L kind n (fun i => Y i q.1) q.2) (s, p) := by
  have h2 : AnalyticAt ℝ (fun q : ℝ × (ℝ × ℝ) => q.2.2) (s, p) := analyticAt_snd.comp analyticAt_snd
  have t (i : ι) : AnalyticAt ℝ (fun q : ℝ × (ℝ × ℝ) => n i * tee L (kind i) (q.2.2 * Y i q.1 - q.2.1)) (s, p) :=
    analyticAt_const.mul (AnalyticAt.comp (g := tee L (kind i)) (tee_analytic hs _ _) (place_analytic (hY i) p))
  have u (i : ι) : AnalyticAt ℝ (fun q : ℝ × (ℝ × ℝ) => fails kind n i * log q.2.2) (s, p) :=
    have l : AnalyticAt ℝ log p.2 := analyticAt_id.log hp
    analyticAt_const.mul (AnalyticAt.comp (g := log) (f := fun q : ℝ × (ℝ × ℝ) => q.2.2) l h2)
  exact Finset.analyticAt_fun_sum _ fun i _ => (u i).add (t i)

lemma gradAt_analytic (hs : Smooth L) (hY : ∀ i, AnalyticAt ℝ (Y i) s) {p : ℝ × ℝ} (hp : 0 < p.2) :
    AnalyticAt ℝ (gradAt L kind n Y) (s, p) := by
  have h2 : AnalyticAt ℝ (fun q : ℝ × (ℝ × ℝ) => q.2.2) (s, p) := analyticAt_snd.comp analyticAt_snd
  have hy (i : ι) : AnalyticAt ℝ (fun q : ℝ × (ℝ × ℝ) => Y i q.1) (s, p) := AnalyticAt.comp (g := Y i) (f := Prod.fst) (hY i) analyticAt_fst
  have t (i : ι) : AnalyticAt ℝ (fun q : ℝ × (ℝ × ℝ) => n i * tee1 L (kind i) (q.2.2 * Y i q.1 - q.2.1)) (s, p) :=
    analyticAt_const.mul (AnalyticAt.comp (g := tee1 L (kind i)) (tee1_analytic hs _ _) (place_analytic (hY i) p))
  exact (Finset.analyticAt_fun_sum _ fun i _ => (t i).neg).prod
    (Finset.analyticAt_fun_sum _ fun i _ => (analyticAt_const.mul (h2.inv hp.ne')).add ((t i).mul (hy i)))

/-- With a failure the second derivative in `(a, b)` is not singular. -/
lemma not_singular (hs : Smooth L) (hn : ∀ i, 0 < n i) (hf : ∃ i, kind i = .failed) (hY : ∀ i, AnalyticAt ℝ (Y i) s) {p : ℝ × ℝ} (hp : 0 < p.2) :
    (fderiv ℝ (gradAt L kind n Y) (s, p) ∘L .inr ℝ ℝ (ℝ × ℝ)).IsInvertible := by
  classical
  set A := fderiv ℝ (gradAt L kind n Y) (s, p) ∘L .inr ℝ ℝ (ℝ × ℝ) with hA
  have line (v : ℝ × ℝ) : A v = (∑ i, -(n i * (deriv (tee1 L (kind i)) (p.2 * Y i s - p.1) * (v.2 * Y i s - v.1))),
      ∑ i, (fails kind n i * (-v.2 / p.2 ^ 2) + n i * (deriv (tee1 L (kind i)) (p.2 * Y i s - p.1) * (v.2 * Y i s - v.1)) * Y i s)) := by
    have h1 : HasDerivAt (fun t : ℝ => ((s, p + t • v) : ℝ × (ℝ × ℝ))) (0, v) 0 := by
      refine (hasDerivAt_const (0 : ℝ) s).prodMk ?_
      simpa using ((hasDerivAt_id' (0 : ℝ)).smul_const v).const_add p
    have h2 : HasFDerivAt (gradAt L kind n Y) (fderiv ℝ (gradAt L kind n Y) (s, p)) (s, p + (0 : ℝ) • v) := by
      simpa using (gradAt_analytic hs hY hp).differentiableAt.hasFDerivAt
    have h3 : HasDerivAt (fun t : ℝ => grad L kind n (fun i => Y i s) (p + t • v)) (A v) 0 :=
      HasFDerivAt.comp_hasDerivAt (l := gradAt L kind n Y) (f := fun t : ℝ => ((s, p + t • v) : ℝ × (ℝ × ℝ))) (0 : ℝ) h2 h1
    exact h3.unique (grad_line (y := fun i => Y i s) hs p v hp)
  have inj : Function.Injective A := by
    refine (injective_iff_map_eq_zero A).mpr fun v hv => ?_
    rw [line v] at hv
    have e1 := congrArg Prod.fst hv
    have e2 := congrArg Prod.snd hv
    simp only [Prod.fst_zero, Prod.snd_zero] at e1 e2
    set c := fun i => n i * -deriv (tee1 L (kind i)) (p.2 * Y i s - p.1) with hc
    have c0 (i : ι) : 0 < c i := mul_pos (hn i) (neg_pos.mpr (tee_bends hs _ _))
    have f0 (i : ι) : 0 ≤ fails kind n i := by unfold fails; split_ifs; exacts [(hn i).le, le_rfl]
    have sum0 : ∑ i, (fails kind n i * (v.2 ^ 2 / p.2 ^ 2) + c i * (v.2 * Y i s - v.1) ^ 2) = 0 := by
      have e3 : v.1 * (∑ i, -(n i * (deriv (tee1 L (kind i)) (p.2 * Y i s - p.1) * (v.2 * Y i s - v.1)))) +
          v.2 * ∑ i, (fails kind n i * (-v.2 / p.2 ^ 2) + n i * (deriv (tee1 L (kind i)) (p.2 * Y i s - p.1) * (v.2 * Y i s - v.1)) * Y i s) = 0 := by
        rw [e1, e2]; ring
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib] at e3
      rw [← neg_eq_zero, ← Finset.sum_neg_distrib, ← e3]
      exact Finset.sum_congr rfl fun i _ => by simp only [hc]; ring
    have nn (i : ι) : 0 ≤ fails kind n i * (v.2 ^ 2 / p.2 ^ 2) + c i * (v.2 * Y i s - v.1) ^ 2 :=
      add_nonneg (mul_nonneg (f0 i) (by positivity)) (mul_nonneg (c0 i).le (sq_nonneg _))
    obtain ⟨i, hi⟩ := hf
    have z := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => nn i).mp sum0 i (Finset.mem_univ i)
    have g1 := mul_nonneg (f0 i) (show 0 ≤ v.2 ^ 2 / p.2 ^ 2 by positivity)
    have g2 := mul_nonneg (c0 i).le (sq_nonneg (v.2 * Y i s - v.1))
    have z1 : fails kind n i * (v.2 ^ 2 / p.2 ^ 2) = 0 := by linarith
    have z2 : c i * (v.2 * Y i s - v.1) ^ 2 = 0 := by linarith
    have fi : fails kind n i = n i := by simp [fails, hi]
    rw [fi, mul_eq_zero, or_iff_right (hn i).ne', div_eq_zero_iff, or_iff_left (by positivity), sq_eq_zero_iff] at z1
    rw [mul_eq_zero, or_iff_right (c0 i).ne', sq_eq_zero_iff, z1] at z2
    ext
    · simp only [Prod.fst_zero]; linarith
    · exact z1
  let e := (LinearEquiv.ofInjectiveEndo A.toLinearMap inj).toContinuousLinearEquiv
  exact ⟨e, by ext <;> rfl⟩

/-- At a highest point the slopes are 0. -/
lemma grad_zero {p : ℝ × ℝ} (hp : p ∈ half) (hm : IsLocalMax (lik L kind n y) p) : grad L kind n y p = 0 := by
  have hp' : 0 < p.2 := hp
  have line (v : ℝ × ℝ) : v.1 * (grad L kind n y p).1 + v.2 * (grad L kind n y p).2 = 0 := by
    have t : Tendsto (fun t : ℝ => p + t • v) (𝓝 0) (𝓝 p) := by
      have : Continuous fun t : ℝ => p + t • v := by fun_prop
      simpa using this.tendsto 0
    refine IsLocalMax.hasDerivAt_eq_zero (f := fun t : ℝ => lik L kind n y (p + t • v)) ?_ (lik_line p v hp')
    filter_upwards [t.eventually hm] with t ht
    simpa using ht
  have h1 := line (1, 0)
  have h2 := line (0, 1)
  simp only [one_mul, zero_mul, add_zero, zero_add] at h1 h2
  exact Prod.ext h1 h2

/-- **The best `(a, b)` and the best log-likelihood are analytic** where the places are. -/
theorem best_analytic (hs : Smooth L) (hn : ∀ i, 0 < n i) (hf : ∃ i, kind i = .failed) {V : Set ℝ} (hV : IsOpen V) (hY : ∀ s ∈ V, ∀ i, AnalyticAt ℝ (Y i) s)
    {p : ℝ → ℝ × ℝ} (hp : OneBest (fun s => lik L kind n fun i => Y i s) V half p) (hpc : ContinuousOn p V) (hsV : s ∈ V) :
    AnalyticAt ℝ p s ∧ AnalyticAt ℝ (fun s => lik L kind n (fun i => Y i s) (p s)) s := by
  have h0 : 0 < (p s).2 := (hp s hsV).1
  have zero (t : ℝ) (ht : t ∈ V) : gradAt L kind n Y (t, p t) = 0 := by
    refine grad_zero (hp t ht).1 ?_
    filter_upwards [isOpen_half.mem_nhds (hp t ht).1] with q hq using hp.le ht hq
  have ha := (gradAt_analytic (kind := kind) (n := n) hs (hY s hsV) h0).contDiffAt (n := ⊤)
  have inv := not_singular (kind := kind) (n := n) hs hn hf (hY s hsV) h0
  have key := ha.eventually_apply_eq_iff_implicitFunction (by simp) inv
  have c : Tendsto (fun t => (t, p t)) (𝓝 s) (𝓝 (s, p s)) := (continuousAt_id.prodMk (hpc.continuousAt (hV.mem_nhds hsV))).tendsto
  have ap : AnalyticAt ℝ p s := by
    refine (ha.contDiffAt_implicitFunction (by simp) inv).analyticAt.congr ?_
    filter_upwards [c.eventually key, hV.mem_nhds hsV] with t h1 h2
    exact h1.mp (by rw [zero t h2, zero s hsV])
  exact ⟨ap, AnalyticAt.comp (g := fun q : ℝ × (ℝ × ℝ) => lik L kind n (fun i => Y i q.1) q.2) (f := fun t => (t, p t)) (lik_analytic hs (hY s hsV) h0) (analyticAt_id.prod ap)⟩

/-! ## One best answer, in the form used here -/

/-- A row as a row of the first page. -/
noncomputable def asRow (kind : ι → Kind) (n y : ι → ℝ) (i : ι) : TimeRow :=
  ⟨match kind i with | .failed => .at (y i) | .running => .within (y i : ℝ) ⊤ | .failedBy => .within ⊥ (y i : ℝ), n i⟩

noncomputable def asRows (kind : ι → Kind) (n y : ι → ℝ) : List TimeRow := Finset.univ.toList.map (asRow kind n y)

lemma lik_is (p : ℝ × ℝ) : lik L kind n y p = ell L (asRows kind n y) p := by
  rw [ell, asRows, List.map_map, Finset.sum_map_toList]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Function.comp, asRow, fails, TimeRow.value]
  cases kind i with
  | failed => simp only [ite_true, tee]; ring
  | running => simp only [reduceCtorEq, ite_false, tee, Law.chance, place_coe, place_top, Law.Fe_top, Law.Fe_coe, zero_mul, zero_add]
  | failedBy => simp only [reduceCtorEq, ite_false, tee, Law.chance, place_coe, place_bot, Law.Fe_bot, Law.Fe_coe, zero_mul, zero_add, sub_zero]

lemma asRows_legal (hn : ∀ i, 0 < n i) : ∀ row ∈ asRows kind n y, row.Legal := by
  intro row h
  obtain ⟨i, -, rfl⟩ := List.mem_map.mp h
  refine ⟨hn i, ?_⟩
  simp only [asRow]
  cases kind i with
  | failed => trivial
  | running => exact ⟨EReal.coe_lt_top _, by simp⟩
  | failedBy => exact ⟨EReal.bot_lt_coe _, by simp⟩

/-- A row that says that its units did not fail at the place `m`. -/
def Against (kind : ι → Kind) (y : ι → ℝ) (m : ℝ) (i : ι) : Prop :=
  match kind i with
  | .failed => y i ≠ m
  | .running => m < y i
  | .failedBy => y i < m

lemma lik_concave (hn : ∀ i, 0 < n i) : ConcaveOn ℝ half (lik L kind n y) :=
  (first_concave L (asRows_legal (kind := kind) (y := y) hn)).congr fun p _ => (lik_is p).symm

/-- With a failure at `m` there is a best answer exactly where some row is against `m`; and then it is the only one. -/
lemma lik_best (hn : ∀ i, 0 < n i) {m : ℝ} (hm : ∃ i, kind i = .failed ∧ y i = m) :
    ((∃ p ∈ half, ∀ q ∈ half, lik L kind n y q ≤ lik L kind n y p) ↔ ∃ i, Against kind y m i) ∧
      ((∃ i, Against kind y m i) → ∃ p ∈ half, ∀ q ∈ half, q ≠ p → lik L kind n y q < lik L kind n y p) := by
  have legal := asRows_legal (kind := kind) (y := y) hn
  have mem (i : ι) : asRow kind n y i ∈ asRows kind n y := List.mem_map_of_mem (Finset.mem_toList.mpr (Finset.mem_univ i))
  obtain ⟨j, hj, hy⟩ := hm
  have hb : ∃ row ∈ asRows kind n y, row.Bounded := ⟨_, mem j, by simp [asRow, hj, TimeRow.Bounded]⟩
  have expl : (¬∃ t : ℝ, ∀ row ∈ asRows kind n y, row.Explained t) ↔ ∃ i, Against kind y m i := by
    have one (i : ι) : ¬(asRow kind n y i).Explained m ↔ Against kind y m i := by
      unfold Against asRow TimeRow.Explained
      cases kind i with
      | failed => exact Iff.rfl
      | running => simp
      | failedBy => simp
    constructor
    · intro h
      push Not at h
      obtain ⟨row, hr, hne⟩ := h m
      obtain ⟨i, -, rfl⟩ := List.mem_map.mp hr
      exact ⟨i, (one i).mp hne⟩
    · rintro ⟨i, hi⟩ ⟨t, ht⟩
      have : y j = t := by simpa [asRow, hj, TimeRow.Explained] using ht _ (mem j)
      exact (one i).mpr hi (by rw [← hy, this]; exact ht _ (mem i))
  simp only [lik_is]
  rw [← expl]
  refine ⟨FirstPageExists.first_best_iff legal hb, fun h => ?_⟩
  obtain ⟨p, ⟨hp, top⟩, one⟩ := (FirstPageExists.first_one_best_iff (L := L) legal hb).mpr h
  exact ⟨p, hp, fun q hq hne => lt_of_le_of_ne (top q hq) fun he => hne (one q ⟨hq, fun q' hq' => he ▸ top q' hq'⟩)⟩

/-- So where the places move there is one best answer at each `s`, and it moves continuously. -/
lemma moving_best (hn : ∀ i, 0 < n i) {V : Set ℝ} (hV : IsOpen V) {Y : ι → ℝ → ℝ} (hY : ∀ i, ContinuousOn (Y i) V) {m : ℝ}
    (hm : ∃ i, kind i = .failed ∧ ∀ s ∈ V, Y i s = m) (ha : ∀ s ∈ V, ∃ i, Against kind (fun i => Y i s) m i) :
    ∃ p : ℝ → ℝ × ℝ, OneBest (fun s => lik L kind n fun i => Y i s) V half p ∧ ContinuousOn p V := by
  have key : ∀ s : ℝ, ∃ p : ℝ × ℝ, s ∈ V → p ∈ half ∧ ∀ q ∈ half, q ≠ p → lik L kind n (fun i => Y i s) q < lik L kind n (fun i => Y i s) p := by
    intro s
    by_cases hs : s ∈ V
    · obtain ⟨j, h1, h2⟩ := hm
      obtain ⟨p, hp⟩ := (lik_best (L := L) (kind := kind) (y := fun i => Y i s) hn ⟨j, h1, h2 s hs⟩).2 (ha s hs)
      exact ⟨p, fun _ => hp⟩
    · exact ⟨0, fun h => absurd h hs⟩
  choose p hp using key
  refine ⟨p, fun s hs => hp s hs, best_moves hV isOpen_half ?_ (fun s _ => lik_concave hn) fun s hs => hp s hs⟩
  have ct (k : Kind) : Continuous (tee L k) := continuous_iff_continuousAt.mpr fun z => (tee_slope k z).continuousAt
  have m1 : MapsTo Prod.fst (V ×ˢ half) V := fun q hq => hq.1
  have c2 : ContinuousOn (fun q : ℝ × (ℝ × ℝ) => q.2.2) (V ×ˢ half) := by fun_prop
  have c1 : ContinuousOn (fun q : ℝ × (ℝ × ℝ) => q.2.1) (V ×ˢ half) := by fun_prop
  have cl : ContinuousOn (fun q : ℝ × (ℝ × ℝ) => log q.2.2) (V ×ˢ half) := c2.log fun q hq => ne_of_gt hq.2
  exact continuousOn_finsetSum _ fun i _ => (continuousOn_const.mul cl).add
    (continuousOn_const.mul ((ct _).comp_continuousOn ((c2.mul ((hY i).comp continuousOn_fst m1)).sub c1)))

/-! ## The laws -/

lemma primitive_analytic {F f : ℝ → ℝ} {g : ℂ → ℂ} (hF : ∀ x, HasDerivAt F (f x) x) (hg : Differentiable ℂ g) (e : ∀ x : ℝ, g x = f x) (x : ℝ) :
    AnalyticAt ℝ F x := by
  obtain ⟨G, hG⟩ := hg.isExactOn_univ
  have aG : AnalyticAt ℂ G x := (show Differentiable ℂ G from fun z => (hG z (mem_univ z)).differentiableAt).analyticAt _
  have hR (t : ℝ) : HasDerivAt (fun t : ℝ => (G t).re) (f t) t := by
    have := (hG t (mem_univ _)).real_of_complex
    rwa [e, Complex.ofReal_re] at this
  have same : F = fun t : ℝ => (G t).re + (F 0 - (G ((0 : ℝ) : ℂ)).re) := by
    funext t
    have h : ∀ u : ℝ, HasDerivAt (fun u => F u - (G u).re) 0 u := fun u => ((hF u).sub (hR u)).congr_deriv (sub_self _)
    have := is_const_of_deriv_eq_zero (fun u => (h u).differentiableAt) (fun u => (h u).deriv) t 0
    linarith
  rw [same]; exact aG.re_ofReal.add analyticAt_const

open OffsetsMixturesHeld in
/-- The normal, the smallest extreme value and the logistic law are such laws: the LogNormal, the Weibull and the LogLogistic. -/
theorem three_smooth : Smooth (stdLaw .normal) ∧ Smooth (stdLaw .smallest) ∧ Smooth (stdLaw .logistic) := by
  have hexp (z : ℝ) : AnalyticAt ℝ exp z := analyticAt_rexp
  have of {l : OffsetsMixturesLaws.Law} (hg : ∀ z, AnalyticAt ℝ l.g z) (hF : ∀ z, AnalyticAt ℝ l.F z) (hb : ∀ z, deriv l.ψ z < 0) : Smooth (stdLaw l) :=
    ⟨fun z => (hg z).log (l.ok.pos z), hF, hb⟩
  refine ⟨of (fun z => ?_) (fun z => ?_) fun z => ?_, of (fun z => ?_) (fun z => ?_) fun z => ?_, of (fun z => ?_) (fun z => ?_) fun z => ?_⟩
  · exact (((analyticAt_id.pow 2).neg.div_const).rexp).div_const
  · refine primitive_analytic (f := OffsetsMixturesLaws.Law.g .normal) (g := fun z => Complex.exp (-z ^ 2 / 2) / allArea) (fun x => OffsetsMixturesLaws.Law.ok .normal |>.density x) ?_ (fun x => ?_) z
    · exact ((differentiable_id.pow 2).neg.div_const 2).cexp.div_const _
    · simp only [OffsetsMixturesLaws.Law.g, bell]; push_cast; rfl
  · have : HasDerivAt (OffsetsMixturesLaws.Law.ψ .normal) (-1) z := hasDerivAt_neg z
    rw [this.deriv]; norm_num
  · exact (analyticAt_id.sub (hexp z)).rexp
  · exact analyticAt_const.sub (hexp z).neg.rexp
  · have : HasDerivAt (OffsetsMixturesLaws.Law.ψ .smallest) (-exp z) z := (hasDerivAt_exp z).const_sub 1
    rw [this.deriv]; exact neg_neg_of_pos (exp_pos z)
  all_goals have p : 0 < 1 + exp (-z) := by positivity
  all_goals have a : AnalyticAt ℝ (fun z => (1 + exp (-z))⁻¹) z := (analyticAt_const.add analyticAt_id.neg.rexp).inv p.ne'
  · exact a.mul (analyticAt_const.sub a)
  · exact a
  · have h : HasDerivAt (fun z : ℝ => (1 + exp (-z))⁻¹) (exp (-z) / (1 + exp (-z)) ^ 2) z :=
      (((hasDerivAt_neg z).exp.const_add 1).fun_inv p.ne').congr_deriv (by ring)
    have : HasDerivAt (OffsetsMixturesLaws.Law.ψ .logistic) (-(2 * (exp (-z) / (1 + exp (-z)) ^ 2))) z := (h.const_mul 2).const_sub 1
    rw [this.deriv]; exact neg_neg_of_pos (by positivity)

end Surpyval.OffsetsMixturesAnalytic

#print axioms Surpyval.OffsetsMixturesAnalytic.best_analytic
#print axioms Surpyval.OffsetsMixturesAnalytic.three_smooth
