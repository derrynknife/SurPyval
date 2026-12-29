import SurpyvalProofs.LimitedShareOwn
import SurpyvalProofs.LimitedShareRows

/-!
# Theorem 8 for a family that can gather at a time

Theorem 8 of `docs/proofs/limited_share.rst` for any family with the densities of `Own` (`LimitedShareOwn.lean`) that can *gather* at every time `t` of its support, with half of those who can fail failed by `t`. `LimitedShareGammaBeta.lean` shows that the Gamma and the Beta can.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.LimitedShareGather

open LimitedShareOnePeak LimitedShareOwn LimitedShareRows

/-- A failed row: at a known time, or after `l` and by `r`. (For a Beta `r` can be 1, or more: the unit failed after `l`.) -/
inductive Failed where
  | at (x : ℝ)
  | within (l r : ℝ)

/-- The time `t` explains the row. -/
def Failed.Explained (t : ℝ) : Failed → Prop
  | .at x => x = t
  | .within l r => l ≤ t ∧ t ≤ r

/-- An exact failure. -/
def Failed.Exact : Failed → Prop
  | .at _ => True
  | .within _ _ => False

/-- An exact failure, or a range with both ends inside the support. -/
def Failed.TwoEnded (X : Set ℝ) : Failed → Prop
  | .at _ => True
  | .within l r => l ∈ X ∧ r ∈ X

/-- A time inside the support, or a range that holds a stretch of it. -/
def Failed.Legal (X : Set ℝ) : Failed → Prop
  | .at x => x ∈ X
  | .within l r => ∃ a b, a < b ∧ Icc a b ⊆ X ∩ Ioc l r

/-- The failed rows and the running units, each with its weight. -/
structure Data where
  failed : List (Failed × ℝ)
  running : List (ℝ × ℝ)

def Data.Legal (X : Set ℝ) (D : Data) : Prop := (∀ r ∈ D.failed, r.1.Legal X ∧ 0 < r.2) ∧ ∀ c ∈ D.running, c.1 ∈ X ∧ 0 < c.2

variable {κ M : Type} [Fintype κ] [TopologicalSpace M]

/-- The density or the chance of a failed row when every unit can fail. -/
noncomputable def chanceOf (F : ExpFam κ) (dens : M → ℝ → ℝ) (m : M) : Failed → ℝ
  | .at x => dens m x
  | .within l r => ∫ x in F.X ∩ Ioc l r, dens m x

/-- `C`: the log-likelihood of the failed rows alone when every unit can fail. -/
noncomputable def failedLik (F : ExpFam κ) (dens : M → ℝ → ℝ) (D : Data) (m : M) : ℝ := (D.failed.map fun r => r.2 * log (chanceOf F dens m r.1)).sum

/-- The log-likelihood, at the share `p` that can fail. -/
noncomputable def allLik (F : ExpFam κ) (dens : M → ℝ → ℝ) (D : Data) (q : ℝ × M) : ℝ :=
  (D.failed.map fun r => r.2 * log (q.1 * chanceOf F dens q.2 r.1)).sum + (D.running.map fun c => c.2 * log (1 - q.1 * byAge F dens q.2 c.1)).sum

variable {F : ExpFam κ} {S : Set M} {nat : M → κ → ℝ} {inv : (κ → ℝ) → M} {dens : M → ℝ → ℝ}

lemma cont_log_mass {T : Set ℝ} (h : F.Part T) : ContinuousOn (fun θ => log (F.mass T θ)) F.Ω := h.strictConvex.convexOn.continuousOn F.open_Ω

/-- The chance to fail in a part of the support. -/
lemma part_chance (h : Own F S nat inv dens) {T : Set ℝ} (hT : F.Part T) {m : M} (hm : m ∈ S) : ∫ x in F.X ∩ T, dens m x = exp (log (F.mass T (nat m)) - F.A (nat m)) := by
  obtain ⟨a, b, hab, hsub⟩ := hT.room
  have ne : F.X.Nonempty := ⟨a, (hsub (left_mem_Icc.mpr hab.le)).1⟩
  rw [setIntegral_congr_fun hT.measX fun x hx => h.eq ne hm x hx.1, integral_const_mul, sub_eq_neg_add, exp_add, exp_log (hT.mass_pos (h.onto m hm))]; rfl

lemma part_chance_cont (h : Own F S nat inv dens) {T : Set ℝ} (hT : F.Part T) : ContinuousOn (fun m => ∫ x in F.X ∩ T, dens m x) S := by
  obtain ⟨a, b, hab, hsub⟩ := hT.room
  have ne : F.X.Nonempty := ⟨a, (hsub (left_mem_Icc.mpr hab.le)).1⟩
  have hu := cont_log_mass (ExpFam.part_univ ne)
  have c : ContinuousOn (fun θ => exp (log (F.mass T θ) - F.A θ)) F.Ω := ((cont_log_mass hT).sub hu).rexp
  exact (c.comp h.cont_to h.onto).congr fun m hm => part_chance h hT hm

lemma range_part {l r : ℝ} (hl : (Failed.within l r).Legal F.X) : F.Part (Ioc l r) := ⟨measurableSet_Ioc, hl⟩

lemma dens_eq (h : Own F S nat inv dens) {x : ℝ} (hx : x ∈ F.X) {m : M} (hm : m ∈ S) : dens m x = exp (-F.A (nat m)) * F.raw (nat m) x := h.eq ⟨x, hx⟩ hm x hx

lemma chance_pos (h : Own F S nat inv dens) {r : Failed} (hr : r.Legal F.X) {m : M} (hm : m ∈ S) : 0 < chanceOf F dens m r := by
  cases r with
  | «at» x => change 0 < dens m x; rw [dens_eq h hr hm]; exact mul_pos (exp_pos _) (F.raw_pos _ hr)
  | within l r => change 0 < ∫ x in F.X ∩ Ioc l r, dens m x; rw [part_chance h (range_part hr) hm]; exact exp_pos _

lemma chance_cont (h : Own F S nat inv dens) {r : Failed} (hr : r.Legal F.X) : ContinuousOn (fun m => chanceOf F dens m r) S := by
  cases r with
  | «at» x =>
    have c : ContinuousOn (fun θ : κ → ℝ => exp (-F.A θ) * F.raw θ x) F.Ω := by
      refine (cont_log_mass (ExpFam.part_univ ⟨x, hr⟩)).neg.rexp.mul (Continuous.continuousOn ?_)
      unfold ExpFam.raw; fun_prop
    exact (c.comp h.cont_to h.onto).congr fun m hm => dens_eq h hr hm
  | within l r => exact part_chance_cont h (range_part hr)

lemma by_cont (h : Own F S nat inv dens) {c : ℝ} (hc : c ∈ F.X) : ContinuousOn (fun m => byAge F dens m c) S := part_chance_cont h (ExpFam.part_Iic hc)

lemma by_range (h : Own F S nat inv dens) {c : ℝ} (hc : c ∈ F.X) {m : M} (hm : m ∈ S) : 0 < byAge F dens m c ∧ byAge F dens m c < 1 := by
  rw [h.byAge_eq hm hc]
  exact ⟨exp_pos _, exp_lt_one_iff.mpr (run_neg hc (h.onto m hm))⟩

/-- With `p` apart: `n_F log p + C`, and what the running units add. -/
lemma all_split (h : Own F S nat inv dens) {D : Data} (hD : D.Legal F.X) {p : ℝ} (hp : 0 < p) {m : M} (hm : m ∈ S) :
    allLik F dens D (p, m) = (D.failed.map Prod.snd).sum * log p + failedLik F dens D m + (D.running.map fun c => c.2 * log (1 - p * byAge F dens m c.1)).sum := by
  unfold allLik failedLik
  congr 1
  have hf := hD.1
  generalize D.failed = l at hf
  induction l with
  | nil => simp
  | cons r l ih =>
    have := chance_pos h (hf r List.mem_cons_self).1 hm
    simp only [List.map_cons, List.sum_cons, ih fun y hy => hf y (List.mem_cons_of_mem _ hy)]
    rw [log_mul hp.ne' this.ne']; ring

/-- **What Theorem 8 supposes of the family**: if some failed row is an exact failure or a range with both ends inside the support, and no one time explains every failed row, `C` goes to minus infinity on every way out of the parameters: outside some closed and bounded set of them it is below any number. -/
def WaysOut (F : ExpFam κ) (S : Set M) (dens : M → ℝ → ℝ) : Prop := ∀ D : Data, D.Legal F.X → (∃ r ∈ D.failed, r.1.TwoEnded F.X) → (¬∃ t, ∀ r ∈ D.failed, r.1.Explained t) →
  ∀ c : ℝ, ∃ K ⊆ S, IsCompact K ∧ ∀ m ∈ S, m ∉ K → failedLik F dens D m < c

/-- There is a highest point. -/
def HasBest (F : ExpFam κ) (S : Set M) (dens : M → ℝ → ℝ) (D : Data) : Prop := ∃ q ∈ Ioc (0 : ℝ) 1 ×ˢ S, ∀ q' ∈ Ioc (0 : ℝ) 1 ×ˢ S, allLik F dens D q' ≤ allLik F dens D q

/-- The first half of Theorem 8, for any family with what is supposed. -/
theorem limited_share_best_of_ways (h : Own F S nat inv dens) (hS : S.Nonempty) (hw : WaysOut F S dens) {D : Data} (hD : D.Legal F.X) (h2 : ∃ r ∈ D.failed, r.1.TwoEnded F.X) (hn : ¬∃ t, ∀ r ∈ D.failed, r.1.Explained t) : HasBest F S dens D := by
  have hC : ContinuousOn (failedLik F dens D) S := by
    unfold failedLik
    have hf := hD.1
    generalize D.failed = l at hf
    induction l with
    | nil => simpa using continuousOn_const
    | cons r l ih =>
      simp only [List.map_cons, List.sum_cons]
      have hr := (hf r List.mem_cons_self).1
      exact (continuousOn_const.mul ((chance_cont h hr).log fun m hm => (chance_pos h hr hm).ne')).add (ih fun y hy => hf y (List.mem_cons_of_mem _ hy))
  have hlev : ∀ c, IsCompact {m ∈ S | c ≤ failedLik F dens D m} := fun c => by
    obtain ⟨K, hK, hc, hlow⟩ := hw D hD h2 hn c
    have e : {m ∈ S | c ≤ failedLik F dens D m} = {m ∈ K | c ≤ failedLik F dens D m} := by
      ext m
      refine ⟨fun hm => ⟨?_, hm.2⟩, fun hm => ⟨hK hm.1, hm.2⟩⟩
      by_contra hk
      exact absurd (hlow m hm.1 hk) (not_lt.mpr hm.2)
    rw [e]
    obtain ⟨T, hT, eT⟩ := (continuousOn_iff_isClosed.mp (hC.mono hK)) (Ici c) isClosed_Ici
    have : {m ∈ K | c ≤ failedLik F dens D m} = K ∩ T := by
      ext m
      constructor
      · intro hm
        have : m ∈ failedLik F dens D ⁻¹' Ici c ∩ K := ⟨hm.2, hm.1⟩
        rw [eT] at this; exact ⟨this.2, this.1⟩
      · intro hm
        have : m ∈ T ∩ K := ⟨hm.2, hm.1⟩
        rw [← eT] at this; exact ⟨this.2, this.1⟩
    rw [this]; exact hc.inter_right hT
  have hR : ContinuousOn (fun q : ℝ × M => (D.running.map fun c => c.2 * log (1 - q.1 * byAge F dens q.2 c.1)).sum) (Ioc 0 1 ×ˢ S) := by
    have hr := hD.2
    generalize D.running = l at hr
    induction l with
    | nil => simpa using continuousOn_const
    | cons c l ih =>
      simp only [List.map_cons, List.sum_cons]
      have hc := (hr c List.mem_cons_self).1
      refine ContinuousOn.add (continuousOn_const.mul (ContinuousOn.log (continuousOn_const.sub (continuousOn_fst.mul ((by_cont h hc).comp continuousOn_snd fun q hq => hq.2))) fun q hq => ?_)) (ih fun y hy => hr y (List.mem_cons_of_mem _ hy))
      have := by_range h hc hq.2
      have h1 := hq.1.1
      have h2 := hq.1.2
      have : q.1 * byAge F dens q.2 c.1 < 1 := by nlinarith
      linarith
  have hR0 : ∀ q ∈ Ioc (0 : ℝ) 1 ×ˢ S, (D.running.map fun c => c.2 * log (1 - q.1 * byAge F dens q.2 c.1)).sum ≤ 0 := fun q hq => by
    refine list_sum_nonpos fun x hx => ?_
    obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hx
    obtain ⟨b0, b1⟩ := by_range h (hD.2 c hc).1 hq.2
    have h1 := hq.1.1
    have h2 := hq.1.2
    exact mul_nonpos_of_nonneg_of_nonpos (hD.2 c hc).2.le (log_nonpos (by nlinarith) (by nlinarith))
  have hpos : 0 < (D.failed.map Prod.snd).sum := by
    obtain ⟨r, hr, -⟩ := h2
    refine List.sum_pos _ (fun n hn => ?_) fun e => ?_
    · obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hn; exact (hD.1 r hr).2
    · rw [List.map_eq_nil_iff] at e; rw [e] at hr; simp at hr
  obtain ⟨q, hq, hb⟩ := best_of_levels hpos hS hC hlev hR hR0
  refine ⟨q, hq, fun q' hq' => ?_⟩
  have := hb q' hq'
  rwa [← all_split h hD hq'.1.1 hq'.2, ← all_split h hD hq.1.1 hq.2] at this

/-- **The family can gather** at a time `t` of its support, as near as wanted, with half failed by `t` and the density there without a limit. -/
def Gathers (F : ExpFam κ) (S : Set M) (dens : M → ℝ → ℝ) : Prop := ∀ t ∈ F.X, ∀ ε : ℝ, 0 < ε → ∃ m ∈ S, byAge F dens m t = 1 / 2 ∧ byAge F dens m (t - ε) ≤ ε ∧ 1 - ε ≤ byAge F dens m (t + ε) ∧ 1 / ε ≤ dens m t

lemma by_mono (h : Own F S nat inv dens) {m : M} (hm : m ∈ S) {T T' : Set ℝ} (hT : MeasurableSet T') (hs : F.X ∩ T ⊆ F.X ∩ T') : ∫ x in F.X ∩ T, dens m x ≤ ∫ x in F.X ∩ T', dens m x := by
  have hd : IntegrableOn (dens m) F.X := by
    by_contra hn
    have := h.total m hm
    rw [integral_undef hn] at this; exact zero_ne_one this
  refine setIntegral_mono_set (hd.mono_set inter_subset_left) ?_ (ae_of_all _ hs)
  exact (ae_restrict_iff' (F.open_X.measurableSet.inter hT)).mpr (ae_of_all _ fun x hx => by
    simp only [Pi.zero_apply]; rw [dens_eq h hx.1 hm]; exact (mul_pos (exp_pos _) (F.raw_pos _ hx.1)).le)

/-- The chance between two times. -/
lemma by_sub (h : Own F S nat inv dens) {m : M} (hm : m ∈ S) {l r : ℝ} (hlr : l ≤ r) : ∫ x in F.X ∩ Ioc l r, dens m x = byAge F dens m r - byAge F dens m l := by
  have hd : IntegrableOn (dens m) F.X := by
    by_contra hn
    have := h.total m hm
    rw [integral_undef hn] at this; exact zero_ne_one this
  have e : F.X ∩ Iic r = (F.X ∩ Iic l) ∪ (F.X ∩ Ioc l r) := by rw [← inter_union_distrib_left, Iic_union_Ioc_eq_Iic hlr]
  unfold byAge
  rw [e, setIntegral_union ((Iic_disjoint_Ioc le_rfl).mono inter_subset_right inter_subset_right) (F.open_X.measurableSet.inter measurableSet_Ioc) (hd.mono_set inter_subset_left) (hd.mono_set inter_subset_left)]; ring

/-- The second half of Theorem 8, for any family that gathers: one time explains every failed row, one of them an exact failure. The log-likelihood has no upper limit. -/
theorem limited_share_none_of_gathers (h : Own F S nat inv dens) (hg : Gathers F S dens) {D : Data} (hD : D.Legal F.X) (he : ∃ r ∈ D.failed, r.1.Exact) {t : ℝ} (ht : ∀ r ∈ D.failed, r.1.Explained t) (B : ℝ) : ∃ q ∈ Ioc (0 : ℝ) 1 ×ˢ S, B < allLik F dens D q := by
  obtain ⟨⟨r0, n0⟩, hr0, hx0⟩ := he
  have r0t : r0 = .at t := by
    have := ht _ hr0
    cases r0 with
    | «at» x => exact congrArg Failed.at this
    | within l r => exact absurd hx0 id
  subst r0t
  have htX : t ∈ F.X := (hD.1 _ hr0).1
  have hn0 : 0 < n0 := (hD.1 _ hr0).2
  -- the ranges keep a quarter of their chance
  have keep : ∀ l r : ℝ, l < r → l ≤ t → t ≤ r → ∀ᶠ ε in 𝓝[>] (0 : ℝ), ∀ m ∈ S, byAge F dens m t = 1 / 2 → byAge F dens m (t - ε) ≤ ε → 1 - ε ≤ byAge F dens m (t + ε) → 1 / 4 ≤ ∫ x in F.X ∩ Ioc l r, dens m x := by
    intro l r hlr hlt htr
    have small : ∀ d : ℝ, 0 < d → ∀ᶠ ε in 𝓝[>] (0 : ℝ), ε < d := fun d hd => mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds hd)
    have mono : ∀ {m : M}, m ∈ S → ∀ {a b : ℝ}, a ≤ b → byAge F dens m a ≤ byAge F dens m b := fun hm _ _ hab => by_mono h hm measurableSet_Iic (inter_subset_inter_right _ (Iic_subset_Iic.mpr hab))
    rcases hlt.eq_or_lt with rfl | hlt
    · filter_upwards [small (r - l) (by linarith), small (1 / 4) (by norm_num)] with ε h1 h2 m hm e1 _ e3
      rw [by_sub h hm hlr.le, e1]
      have := mono hm (show l + ε ≤ r by linarith); linarith
    · filter_upwards [small (t - l) (by linarith), small (1 / 4) (by norm_num)] with ε h1 h2 m hm e1 e2 _
      rw [by_sub h hm hlr.le]
      have h3 := mono hm (show l ≤ t - ε by linarith)
      have h4 := mono hm htr; linarith
  have all : ∀ᶠ ε in 𝓝[>] (0 : ℝ), ∀ r ∈ D.failed, ∀ m ∈ S, byAge F dens m t = 1 / 2 → byAge F dens m (t - ε) ≤ ε → 1 - ε ≤ byAge F dens m (t + ε) → 1 / ε ≤ dens m t → r.2 * log (1 / 8) ≤ r.2 * log (1 / 2 * chanceOf F dens m r.1) := by
    have hf := hD.1
    clear hr0
    generalize D.failed = L at hf ht
    induction L with
    | nil => exact Eventually.of_forall fun ε r hr => by simp at hr
    | cons r L ih =>
      have ih := ih (fun y hy => hf y (List.mem_cons_of_mem _ hy)) (fun y hy => ht y (List.mem_cons_of_mem _ hy))
      obtain ⟨hl, hn⟩ := hf r List.mem_cons_self
      have hE := ht r List.mem_cons_self
      have one : ∀ᶠ ε in 𝓝[>] (0 : ℝ), ∀ m ∈ S, byAge F dens m t = 1 / 2 → byAge F dens m (t - ε) ≤ ε → 1 - ε ≤ byAge F dens m (t + ε) → 1 / ε ≤ dens m t → 1 / 4 ≤ chanceOf F dens m r.1 := by
        obtain ⟨r, n⟩ := r
        cases r with
        | «at» x =>
          have hE : x = t := hE
          subst hE
          filter_upwards [mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds (show (0 : ℝ) < 4 by norm_num)), self_mem_nhdsWithin] with ε h1 h2 m _ _ _ _ h3
          have h2 : 0 < ε := h2
          have h1 : ε < 4 := h1
          exact (one_div_le_one_div_of_le h2 h1.le).trans h3
        | within l r =>
          obtain ⟨a, b, hab, hsub⟩ := hl
          have hlr : l < r := (hsub (left_mem_Icc.mpr hab.le)).2.1.trans_le (hsub (left_mem_Icc.mpr hab.le)).2.2
          filter_upwards [keep l r hlr hE.1 hE.2] with ε hε m hm e1 e2 e3 _ using hε m hm e1 e2 e3
      filter_upwards [ih, one] with ε h1 h2 y hy m hm e1 e2 e3 e4
      rcases List.mem_cons.mp hy with rfl | hy
      · have := h2 m hm e1 e2 e3 e4
        exact mul_le_mul_of_nonneg_left (log_le_log (by norm_num) (by linarith)) hn.le
      · exact h1 y hy m hm e1 e2 e3 e4
  -- what the others add is at least a number
  set K := (D.failed.map fun r => r.2 * log (1 / 8)).sum + (D.running.map fun c => c.2 * log (1 / 2)).sum with hK
  have grow : ∀ᶠ ε in 𝓝[>] (0 : ℝ), B - K < n0 * (log (1 / 2 * (1 / ε)) - log (1 / 8)) := by
    have h1 : Tendsto (fun ε : ℝ => 1 / 2 * (1 / ε)) (𝓝[>] 0) atTop := by
      simp only [one_div]; exact tendsto_inv_nhdsGT_zero.const_mul_atTop (by norm_num)
    have h2 := ((tendsto_log_atTop.comp h1).atTop_add (tendsto_const_nhds (x := -log (1 / 8)))).const_mul_atTop hn0
    filter_upwards [h2.eventually_gt_atTop (B - K)] with ε hε
    simpa [sub_eq_add_neg, Function.comp] using hε
  obtain ⟨ε, ⟨hall, hgrow⟩, hε⟩ := ((all.and grow).and self_mem_nhdsWithin).exists
  have hε : 0 < ε := hε
  obtain ⟨m, hm, e1, e2, e3, e4⟩ := hg t htX ε hε
  refine ⟨(1 / 2, m), ⟨⟨by norm_num, by norm_num⟩, hm⟩, ?_⟩
  have run : (D.running.map fun c => c.2 * log (1 / 2)).sum ≤ (D.running.map fun c => c.2 * log (1 - 1 / 2 * byAge F dens m c.1)).sum := by
    refine List.sum_le_sum fun c hc => mul_le_mul_of_nonneg_left (log_le_log (by norm_num) ?_) (hD.2 c hc).2.le
    have := (by_range h (hD.2 c hc).1 hm).2; linarith
  -- the exact failure
  have fail : (D.failed.map fun r => r.2 * log (1 / 8)).sum + n0 * (log (1 / 2 * dens m t) - log (1 / 8)) ≤ (D.failed.map fun r => r.2 * log (1 / 2 * chanceOf F dens m r.1)).sum := by
    have each := fun r hr => hall r hr m hm e1 e2 e3 e4
    generalize D.failed = L at hr0 each
    induction L with
    | nil => simp at hr0
    | cons r L ih =>
      simp only [List.map_cons, List.sum_cons]
      rcases List.mem_cons.mp hr0 with rfl | hr
      · have := List.sum_le_sum (l := L) (f := fun r => r.2 * log (1 / 8)) (g := fun r => r.2 * log (1 / 2 * chanceOf F dens m r.1)) fun y hy => each y (List.mem_cons_of_mem _ hy)
        change n0 * log (1 / 8) + _ + _ ≤ n0 * log (1 / 2 * dens m t) + _
        linarith
      · have := ih hr fun y hy => each y (List.mem_cons_of_mem _ hy)
        have := each r List.mem_cons_self
        linarith
  have more : n0 * (log (1 / 2 * (1 / ε)) - log (1 / 8)) ≤ n0 * (log (1 / 2 * dens m t) - log (1 / 8)) := mul_le_mul_of_nonneg_left (sub_le_sub_right (log_le_log (by positivity) (by linarith)) _) hn0.le
  unfold allLik
  change B < (D.failed.map fun r => r.2 * log (1 / 2 * chanceOf F dens m r.1)).sum + (D.running.map fun c => c.2 * log (1 - 1 / 2 * byAge F dens m c.1)).sum
  linarith

end Surpyval.LimitedShareGather

#print axioms Surpyval.LimitedShareGather.limited_share_best_of_ways
#print axioms Surpyval.LimitedShareGather.limited_share_none_of_gathers
