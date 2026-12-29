import SurpyvalProofs.EquivalenceBest

/-!
# A power rate of ageing since a service, both numbers free

`docs/proofs/equivalence_ageing.rst`, Theorem 9, its second part. At the time `s` since the last service an item ages at the rate `1 + (s / θ)^p`. A history is the list of the times between its services, the last one being the time since the last service.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalencePower

open Surpyval.DirectSpacingsLaw Surpyval.EquivalenceModel Surpyval.EquivalenceBest

/-- What is known of a unit, by its history. -/
inductive Seen where
  | failedAt (g : List ℝ)
  | running (g : List ℝ)
  | failedBy (g : List ℝ)
  | failedBetween (l r : List ℝ)

/-- The two clocks of a history at the power `p`: its age, and what it has gathered of `s^p`. -/
noncomputable def readings (p : ℝ) (g : List ℝ) : ℝ × ℝ := (g.sum, (g.map fun s => s ^ (p + 1) / (p + 1)).sum)

/-- The unit as a row on two clocks, at the power `p`. -/
noncomputable def Seen.at (p : ℝ) : Seen → Row
  | .failedAt g => .failedAt (readings p g)
  | .running g => .running (readings p g)
  | .failedBy g => .failedBy (readings p g)
  | .failedBetween l r => .failedBetween (readings p l) (readings p r)

/-- The time since the last service at which the unit was seen to fail. -/
def Seen.last : Seen → ℝ
  | .failedAt g => g.getLastD 0
  | _ => 0

/-- Its histories. -/
def Seen.all : Seen → List (List ℝ)
  | .failedAt g | .running g | .failedBy g => [g]
  | .failedBetween l r => [l, r]

/-- An interval has some width. -/
def Seen.Forward : Seen → Prop
  | .failedBetween l r => l.sum < r.sum
  | _ => True

variable {ι : Type*} [Fintype ι] {K : Law}

/-- The likelihood at `θ`, `p` and the life's `a` and `b`: that of the first part of the theorem at `κ = θ^(-p)`. -/
noncomputable def lik (K : Law) (u : ι → Seen) (n : ι → ℝ) (theta p a b : ℝ) : ℝ :=
  powerLik K ⟨fun i => (u i).at p, n⟩ (fun i => (u i).last ^ p) (theta ^ (-p)) a b

/-- The age that it goes by is the sum over the gaps of the page: `∫ 1 + (s / θ)^p` from 0 to the gap. -/
lemma clock_readings {theta p : ℝ} (ht : 0 < theta) (hp : 0 < p) {g : List ℝ} (hg : ∀ s ∈ g, 0 < s) :
    clock (theta ^ (-p)) (readings p g) = (g.map fun s => s + s * (s / theta) ^ p / (p + 1)).sum := by
  induction g with
  | nil => simp [clock, readings]
  | cons s g ih =>
    have h := ih fun x hx => hg x (List.mem_cons_of_mem _ hx)
    have hs := hg s (List.mem_cons_self ..)
    simp only [clock, readings, List.sum_cons, List.map_cons] at h ⊢
    rw [← h, rpow_add_one hs.ne', rpow_neg ht.le, div_rpow hs.le ht.le]
    field_simp; ring

lemma sum_pos_of {g : List ℝ} (h0 : g ≠ []) (hg : ∀ s ∈ g, 0 < s) : 0 < g.sum := List.sum_pos g hg h0

/-- Along `(m / θ)^p = √p` what is added to an age goes to 0. -/
lemma clock_to {m : ℝ} (hm : 0 < m) {g : List ℝ} (hg : ∀ s ∈ g, 0 < s ∧ s ≤ m) :
    Tendsto (fun p : ℝ => clock (√p / m ^ p) (readings p g)) atTop (𝓝 g.sum) := by
  have small : Tendsto (fun p : ℝ => √p / (p + 1) * g.sum) atTop (𝓝 0) := by
    have h1 : Tendsto (fun p : ℝ => √p / (p + 1)) atTop (𝓝 0) := by
      have h2 : Tendsto (fun p : ℝ => (√p)⁻¹) atTop (𝓝 0) := (tendsto_sqrt_atTop).inv_tendsto_atTop
      refine squeeze_zero' (by filter_upwards [eventually_ge_atTop 0] with p hp using by positivity) ?_ h2
      filter_upwards [eventually_gt_atTop 0] with p hp
      have := sq_sqrt hp.le
      rw [inv_eq_one_div, div_le_div_iff₀ (by positivity) (sqrt_pos.2 hp)]
      nlinarith [sqrt_nonneg p]
    simpa using h1.mul_const g.sum
  have both : ∀ p : ℝ, 0 < p → 0 ≤ √p / m ^ p * (readings p g).2 ∧ √p / m ^ p * (readings p g).2 ≤ √p / (p + 1) * g.sum := fun p hp => by
    have hmp : 0 < m ^ p := rpow_pos_of_pos hm p
    simp only [readings]
    clear small
    induction g with
    | nil => simp
    | cons s g ih =>
      obtain ⟨h1, h2⟩ := ih fun x hx => hg x (List.mem_cons_of_mem _ hx)
      obtain ⟨hs, hsm⟩ := hg s (List.mem_cons_self ..)
      have h3 : s ^ p ≤ m ^ p := rpow_le_rpow hs.le hsm hp.le
      have h5 : 0 < s ^ p := rpow_pos_of_pos hs p
      have h4 : √p / m ^ p * (s ^ (p + 1) / (p + 1)) = √p / (p + 1) * s * (s ^ p / m ^ p) := by rw [rpow_add_one hs.ne']; field_simp
      have h6 : √p / (p + 1) * s * (s ^ p / m ^ p) ≤ √p / (p + 1) * s := mul_le_of_le_one_right (by positivity) ((div_le_one hmp).2 h3)
      simp only [List.map_cons, List.sum_cons, mul_add]
      rw [h4]
      exact ⟨by positivity, by linarith⟩
  have h0 : Tendsto (fun p : ℝ => √p / m ^ p * (readings p g).2) atTop (𝓝 0) :=
    squeeze_zero' (by filter_upwards [eventually_gt_atTop 0] with p hp using (both p hp).1) (by filter_upwards [eventually_gt_atTop 0] with p hp using (both p hp).2) small
  simpa [clock, readings] using h0.const_add g.sum

lemma cdf_at {T : ℝ} (hT : 0 < T) : ContinuousAt (fun T => cdf K 0 1 T) T := by
  have h : ContinuousAt (fun T => K.F (1 * log T - 0)) T := (cont_F K).continuousAt.comp (((continuousAt_log hT.ne').const_mul 1).sub continuousAt_const)
  refine h.congr ?_
  filter_upwards [lt_mem_nhds hT] with x hx using by rw [cdf, ite_eq_left hx]

lemma dens_at {T : ℝ} (hT : 0 < T) : ContinuousAt (fun T => dens K 0 1 T) T := by
  have hphi : Continuous K.phi := K.smooth.continuous.rexp
  have h : ContinuousAt (fun T => 1 * K.phi (1 * log T - 0)) T := (hphi.continuousAt.comp (((continuousAt_log hT.ne').const_mul 1).sub continuousAt_const)).const_mul 1
  refine h.congr ?_
  filter_upwards [lt_mem_nhds hT] with x hx using by rw [dens, ite_eq_left hx]

/-- **Theorem 9**, 2, of equivalence_ageing.rst (power rate, `θ` and `p` both free; failures at known ages and any censoring). There is no upper limit if some failure is at the longest time since a service of any row. -/
theorem power_rate_no_limit {u : ι → Seen} {n : ι → ℝ} (hn : ∀ i, 0 < n i) (hpos : ∀ i, ∀ g ∈ (u i).all, g ≠ [] ∧ ∀ s ∈ g, 0 < s) (hfor : ∀ i, (u i).Forward)
    (hlong : ∃ e g, u e = .failedAt g ∧ ∀ i, ∀ q ∈ (u i).all, ∀ s ∈ q, s ≤ g.getLastD 0) (M : ℝ) :
    ∃ theta p a b, 0 < theta ∧ 0 < p ∧ 0 < b ∧ M < lik K u n theta p a b := by
  classical
  obtain ⟨e, ge, he, hlong⟩ := hlong
  set m := ge.getLastD 0 with hm
  have hge : ge ≠ [] ∧ ∀ s ∈ ge, 0 < s := hpos e ge (by rw [he]; simp [Seen.all])
  have hm0 : 0 < m := by
    refine hge.2 _ ?_
    rw [hm, List.getLastD_eq_getLast?, List.getLast?_eq_getLast_of_ne_nil hge.1]; exact List.getLast_mem hge.1
  set kap : ℝ → ℝ := fun p => √p / m ^ p with hkap
  have good : ∀ i, ∀ g ∈ (u i).all, Tendsto (fun p => clock (kap p) (readings p g)) atTop (𝓝 g.sum) ∧ 0 < g.sum := fun i g hg =>
    ⟨clock_to hm0 fun s hs => ⟨(hpos i g hg).2 s hs, hlong i g hg s hs⟩, sum_pos_of (hpos i g hg).1 (hpos i g hg).2⟩
  -- each row but for the rates keeps a chance
  have rows : ∀ i, ∃ c > 0, ∀ᶠ p in atTop, c ≤ ((u i).at p).term K (clock (kap p)) 0 1 / (match u i with | .failedAt g => clock (kap p) (readings p g) | _ => 1) := by
    have keep : ∀ {f : ℝ → ℝ} {l : ℝ}, 0 < l → Tendsto f atTop (𝓝 l) → ∃ c > 0, ∀ᶠ p in atTop, c ≤ f p := fun {f l} hl h =>
      ⟨l / 2, by linarith, (h.eventually (lt_mem_nhds (by linarith : l / 2 < l))).mono fun _ h => h.le⟩
    intro i
    have hg := good i
    have hf := hfor i
    cases hu : u i with
    | failedAt g =>
      obtain ⟨h1, h2⟩ := hg g (by rw [hu]; simp [Seen.all])
      refine keep (l := dens K 0 1 g.sum / g.sum) (div_pos ?_ h2) (((dens_at h2).tendsto.comp h1).div h1 h2.ne')
      rw [dens, ite_eq_left h2]; exact mul_pos one_pos (K.phi_pos _)
    | running g =>
      obtain ⟨h1, h2⟩ := hg g (by rw [hu]; simp [Seen.all])
      exact keep (l := (1 - cdf K 0 1 g.sum) / 1) (div_pos (sub_pos.2 (cdf_lt_one _ _ _)) one_pos) ((((cdf_at h2).tendsto.comp h1).const_sub 1).div_const 1)
    | failedBy g =>
      obtain ⟨h1, h2⟩ := hg g (by rw [hu]; simp [Seen.all])
      refine keep (l := cdf K 0 1 g.sum / 1) (div_pos ?_ one_pos) (((cdf_at h2).tendsto.comp h1).div_const 1)
      rw [cdf, ite_eq_left h2]; exact K.F_pos _
    | failedBetween l r =>
      obtain ⟨h1, h2⟩ := hg l (by rw [hu]; simp [Seen.all])
      obtain ⟨h3, h4⟩ := hg r (by rw [hu]; simp [Seen.all])
      rw [hu] at hf
      refine keep (l := (cdf K 0 1 r.sum - cdf K 0 1 l.sum) / 1) (div_pos (sub_pos.2 ?_) one_pos) ((((cdf_at h4).tendsto.comp h3).sub ((cdf_at h2).tendsto.comp h1)).div_const 1)
      rw [cdf, cdf, ite_eq_left h2, ite_eq_left h4]
      exact K.F_strictMono (by have := log_lt_log h2 hf; linarith)
  choose c c0 hc using rows
  set P := ∏ i, c i ^ n i with hP
  have P0 : 0 < P := Finset.prod_pos fun i _ => rpow_pos_of_pos (c0 i) _
  have lim : Tendsto (fun p : ℝ => P * (1 + √p) ^ n e) atTop atTop :=
    ((tendsto_rpow_atTop (hn e)).comp (tendsto_atTop_add_const_left _ 1 tendsto_sqrt_atTop)).const_mul_atTop P0
  obtain ⟨p, h1, h2, h3⟩ := ((eventually_all.2 hc).and ((lim.eventually_gt_atTop M).and (eventually_gt_atTop 0))).exists
  have hmp : 0 < m ^ p := rpow_pos_of_pos hm0 p
  have k0 : 0 < kap p := div_pos (sqrt_pos.2 h3) hmp
  refine ⟨kap p ^ (-(1 / p)), p, 0, 1, rpow_pos_of_pos k0 _, h3, one_pos, h2.trans_le ?_⟩
  have hk : (kap p ^ (-(1 / p))) ^ (-p) = kap p := by
    rw [← rpow_mul k0.le]; have : -(1 / p) * -p = 1 := by field_simp
    rw [this, rpow_one]
  rw [lik, hk, powerLik, Data.lik, ← Finset.prod_mul_distrib]
  -- the rates
  let rate : ι → ℝ := fun i => match u i with | .failedAt _ => 1 + kap p * (u i).last ^ p | _ => 1
  have rate1 : ∀ i, 1 ≤ rate i := fun i => by
    have hi := hpos i
    cases hu : u i with
    | failedAt g =>
      have h := hi g (by rw [hu]; simp [Seen.all])
      have : 0 ≤ g.getLastD 0 := by
        rw [List.getLastD_eq_getLast?, List.getLast?_eq_getLast_of_ne_nil h.1]; exact (h.2 _ (List.getLast_mem h.1)).le
      have := mul_nonneg k0.le (rpow_nonneg this p)
      simp only [rate, hu, Seen.last]; linarith
    | _ => simp [rate, hu]
  have rate2 : rate e = 1 + √p := by
    simp only [rate, he, Seen.last]
    rw [← hm, hkap]; field_simp
  have term_eq : ∀ i, (match ((⟨fun i => (u i).at p, n⟩ : Data ι).row i) with | .failedAt r => (1 + kap p * (u i).last ^ p) / clock (kap p) r | _ => 1) ^ n i * ((u i).at p).term K (clock (kap p)) 0 1 ^ n i =
      (rate i * (((u i).at p).term K (clock (kap p)) 0 1 / (match u i with | .failedAt g => clock (kap p) (readings p g) | _ => 1))) ^ n i := fun i => by
    have hi := (c0 i).trans_le (h1 i)
    cases hu : u i with
    | failedAt g =>
      have hg := (hpos i g (by rw [hu]; simp [Seen.all]))
      have hU : 0 ≤ (readings p g).2 := by
        refine List.sum_nonneg fun x hx => ?_
        obtain ⟨s, hs, rfl⟩ := List.mem_map.1 hx
        exact div_nonneg (rpow_nonneg (hg.2 s hs).le _) (by linarith)
      have hT : 0 < clock (kap p) (readings p g) := add_pos_of_pos_of_nonneg (sum_pos_of hg.1 hg.2) (mul_nonneg k0.le hU)
      have r1 := rate1 i
      simp only [rate, hu, Seen.last] at r1 ⊢
      simp only [Seen.at, Row.term]
      rw [← mul_rpow (div_nonneg (zero_le_one.trans r1) hT.le) (dens_nonneg one_pos _)]
      congr 1; ring
    | _ => simp [rate, hu, Seen.at]
  calc P * (1 + √p) ^ n e = P * rate e ^ n e := by rw [rate2]
    _ ≤ P * ∏ i, rate i ^ n i := by
        refine mul_le_mul_of_nonneg_left ?_ P0.le
        rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ e)]
        refine le_mul_of_one_le_right (rpow_nonneg (by linarith [rate1 e]) _) ?_
        calc (1 : ℝ) = ∏ _i ∈ Finset.univ.erase e, (1 : ℝ) := Finset.prod_const_one.symm
          _ ≤ _ := Finset.prod_le_prod₀ (fun _ _ => zero_le_one) fun i _ => one_le_rpow (rate1 i) (hn i).le
    _ = ∏ i, (rate i * c i) ^ n i := by
        rw [hP, mul_comm, ← Finset.prod_mul_distrib]
        exact Finset.prod_congr rfl fun i _ => (mul_rpow (by linarith [rate1 i]) (c0 i).le).symm
    _ ≤ _ := by
        refine Finset.prod_le_prod₀ (fun i _ => rpow_nonneg (mul_nonneg (by linarith [rate1 i]) (c0 i).le) _) fun i _ => ?_
        refine le_trans ?_ (term_eq i).ge
        exact rpow_le_rpow (mul_nonneg (by linarith [rate1 i]) (c0 i).le) (mul_le_mul_of_nonneg_left (h1 i) (by linarith [rate1 i])) (hn i).le

end Surpyval.EquivalencePower

#print axioms Surpyval.EquivalencePower.power_rate_no_limit
