import SurpyvalProofs.LimitedShareOwn

/-!
# When the plain fit says whether the share is 1

Theorem 8 (d) of `docs/proofs/weibull_direct_late.rst`. The data are exact failures, `r` of them by weight, and units still running, `m` of them, all at one age `T`. A share `p` of the units can fail at all.
The family is any with the density `k(x) e^(θ · T(x) - A(θ))` in its own parameters (`Own`); `LimitedShareFamilies.lean` and `LimitedShareFamiliesMore.lean` show that the Normal, LogNormal, Gamma, Beta, InverseGaussian, Exponential and Rayleigh are such.

* `share_one_iff`: a best answer of the plain fit, with the share 1, is above every other member exactly if its chance to fail by `T` is at most `r / (r + m)`.
* `share_less`: if that chance is more, a best answer has a share `p` below 1, `p F(T) = r / (r + m)`, and its law is the only best one of the failures alone, given that they failed by `T`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.LimitedSharePlain

open LimitedShareGap LimitedShareOnePeak LimitedShareOwn

variable {κ M : Type} [Fintype κ] [TopologicalSpace M] {F : ExpFam κ} {S : Set M} {nat : M → κ → ℝ} {inv : (κ → ℝ) → M} {dens : M → ℝ → ℝ} {xs cs : List (ℝ × ℝ)}

/-- `r`, or `m`: the sum of the weights. -/
noncomputable def total (l : List (ℝ × ℝ)) : ℝ := (l.map Prod.snd).sum

/-- The log-likelihood of the failures alone, given that they failed by `T`. -/
noncomputable def aloneLik (F : ExpFam κ) (dens : M → ℝ → ℝ) (xs : List (ℝ × ℝ)) (T : ℝ) (m : M) : ℝ := (xs.map fun x => x.2 * log (dens m x.1 / byAge F dens m T)).sum

variable {T : ℝ}

lemma total_pos {l : List (ℝ × ℝ)} (h : ∀ x ∈ l, 0 < x.2) (hne : l ≠ []) : 0 < total l :=
  List.sum_pos _ (fun n hn => by obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hn; exact h x hx) (by simpa using hne)

/-- `W` when all running units are at `T`. -/
lemma pull_one (hT : ∀ c ∈ cs, c.1 = T) (θ : κ → ℝ) (φ : ℝ) : pullSum (runList F cs) θ φ = total cs * pull (φ + (F.B T θ - F.A θ)) := by
  unfold pullSum runList total
  induction cs with
  | nil => simp
  | cons c cs ih =>
    have e := hT c List.mem_cons_self
    have := ih fun c hc => hT c (List.mem_cons_of_mem _ hc)
    simp only [List.map_cons, List.sum_cons, this, e]; ring

/-- `n_F - W` is above, at or below 0 as `p F(T)` is below, at or above `r / (r + m)`. -/
lemma pull_share (hD : FamData F xs cs) (hcs : cs ≠ []) (hT : ∀ c ∈ cs, c.1 = T) {θ : κ → ℝ} (hθ : θ ∈ F.Ω) {φ : ℝ} (hφ : φ ≤ 0) :
    (pullSum (runList F cs) θ φ ≤ total xs ↔ exp (φ + (F.B T θ - F.A θ)) ≤ total xs / (total xs + total cs)) ∧
      (pullSum (runList F cs) θ φ = total xs ↔ exp (φ + (F.B T θ - F.A θ)) = total xs / (total xs + total cs)) := by
  obtain ⟨c0, hc0⟩ := List.exists_mem_of_ne_nil cs hcs
  have hTX : T ∈ F.X := hT c0 hc0 ▸ (hD.running c0 hc0).1
  have r0 := total_pos (fun x hx => (hD.exact x hx).2) hD.one
  have m0 := total_pos (fun c hc => (hD.running c hc).2) hcs
  have q1 : 0 < 1 - exp (φ + (F.B T θ - F.A θ)) := by
    have := exp_lt_one_iff.mpr (by linarith [run_neg hTX hθ] : φ + (F.B T θ - F.A θ) < 0); linarith
  rw [pull_one hT]; unfold pull
  constructor
  · rw [← mul_div_assoc, div_le_iff₀ q1, le_div_iff₀ (by linarith)]
    constructor <;> intro h <;> nlinarith
  · rw [← mul_div_assoc, div_eq_iff q1.ne', eq_div_iff (by linarith)]
    constructor <;> intro h <;> linarith

/-- Where the slope in `θ` is 0 and `W ≤ n_F`, `U` is lower at every other `θ`. -/
lemma tilt_top (hD : FamData F xs cs) (hcs : cs ≠ []) {θ₀ : κ → ℝ} (hθ₀ : θ₀ ∈ F.Ω) {φ₀ : ℝ} (hφ₀ : φ₀ ≤ 0) (hW : pullSum (runList F cs) θ₀ φ₀ ≤ total xs)
    (h1 : ∀ v : κ → ℝ, HasDerivAt (fun t : ℝ => famLik F xs cs (θ₀ + t • v) φ₀) 0 0) {θ : κ → ℝ} (hθ : θ ∈ F.Ω) (hne : θ ≠ θ₀) :
    tiltLik (exactLik F xs) (runList F cs) θ₀ φ₀ θ < tiltLik (exactLik F xs) (runList F cs) θ₀ φ₀ θ₀ := by
  have hconc := tilt_concave hD hcs hθ₀ hφ₀ hW
  set U := tiltLik (exactLik F xs) (runList F cs) θ₀ φ₀ with hUdef
  have line : ∀ θ ∈ F.Ω, U θ ≤ U θ₀ := fun θ hθ => by
    obtain ⟨d, e1, e2⟩ := slopes_agree hD hθ₀ hφ₀ (θ - θ₀)
    rw [← (h1 (θ - θ₀)).unique e1] at e2
    have hc : ConcaveOn ℝ (Icc (0 : ℝ) 1) fun t : ℝ => U (θ₀ + t • (θ - θ₀)) := by
      refine ⟨convex_Icc 0 1, fun x hx y hy a b ha hb hab => ?_⟩
      have inΩ : ∀ x ∈ Icc (0 : ℝ) 1, θ₀ + x • (θ - θ₀) ∈ F.Ω := fun x hx => by
        have := F.convex hθ₀ hθ (sub_nonneg.mpr hx.2) hx.1 (by ring)
        have e : (1 - x) • θ₀ + x • θ = θ₀ + x • (θ - θ₀) := by rw [sub_smul, one_smul, smul_sub]; abel
        rwa [e] at this
      have := hconc.concaveOn.2 (inΩ x hx) (inΩ y hy) ha hb hab
      have e : a • (θ₀ + x • (θ - θ₀)) + b • (θ₀ + y • (θ - θ₀)) = θ₀ + (a • x + b • y) • (θ - θ₀) := by
        rw [smul_add, smul_add, smul_smul, smul_smul, smul_eq_mul, smul_eq_mul, add_smul, add_add_add_comm, ← add_smul, hab, one_smul]
      rw [e] at this; exact this
    have := flat_line hc e2 (right_mem_Icc.mpr zero_le_one)
    simpa using this
  have hm := hconc.2 hθ hθ₀ hne (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
  have := line _ (F.convex hθ hθ₀ (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num))
  simp only [smul_eq_mul] at hm
  linarith

/-- With `W = n_F`, `U` is the log-likelihood of the failures alone. -/
lemma tilt_alone (h : Own F S nat inv dens) (hD : FamData F xs cs) (hT : ∀ c ∈ cs, c.1 = T) (hTX : T ∈ F.X) {θ₀ : κ → ℝ} {φ₀ : ℝ} (hW : pullSum (runList F cs) θ₀ φ₀ = total xs) {m : M} (hm : m ∈ S) :
    tiltLik (exactLik F xs) (runList F cs) θ₀ φ₀ (nat m) = aloneLik F dens xs T m := by
  have e1 : ((runList F cs).map fun j => j.1 * pull (φ₀ + j.2 θ₀) * j.2 (nat m)).sum = pullSum (runList F cs) θ₀ φ₀ * (F.B T (nat m) - F.A (nat m)) := by
    unfold pullSum runList; clear hW hD
    induction cs with
    | nil => simp
    | cons c cs ih =>
      have e := hT c List.mem_cons_self
      have := ih fun c hc => hT c (List.mem_cons_of_mem _ hc)
      simp only [List.map_cons, List.sum_cons, this, e]; ring
  unfold tiltLik; rw [e1, hW]
  unfold exactLik total aloneLik
  have hx := fun x hx => (hD.exact x hx).1
  clear hW hD e1
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have x0 := hx x List.mem_cons_self
    have r := F.raw_pos (nat m) x0
    have := ih fun y hy => hx y (List.mem_cons_of_mem _ hy)
    simp only [List.map_cons, List.sum_cons]
    rw [← this, h.eq ⟨_, x0⟩ hm _ x0, h.byAge_eq hm hTX, log_div (by positivity) (exp_pos _).ne', log_mul (exp_pos _).ne' r.ne', log_exp, log_exp]; ring

/-- A best answer of the plain fit is flat in `θ`. -/
lemma plain_flat (h : Own F S nat inv dens) (hD : FamData F xs cs) {m₁ : M} (hm₁ : m₁ ∈ S) (best : ∀ m ∈ S, ownLik F dens xs cs (m, 1) ≤ ownLik F dens xs cs (m₁, 1)) (v : κ → ℝ) :
    HasDerivAt (fun t : ℝ => famLik F xs cs (nat m₁ + t • v) 0) 0 0 := by
  obtain ⟨d, e1, -⟩ := slopes_agree hD (h.onto _ hm₁) le_rfl v
  have hmax : IsLocalMax (fun t : ℝ => famLik F xs cs (nat m₁ + t • v) 0) 0 := by
    have near : ∀ᶠ t in 𝓝 (0 : ℝ), nat m₁ + t • v ∈ F.Ω := (by fun_prop : Continuous fun t : ℝ => nat m₁ + t • v).continuousAt.eventually (F.open_Ω.mem_nhds (by simpa using h.onto _ hm₁))
    filter_upwards [near] with t ht
    have := best _ (h.fro _ ht)
    rw [h.lik hD (h.fro _ ht) one_pos, h.lik hD hm₁ one_pos, h.right _ ht, log_one] at this
    simpa using this
  rwa [hmax.hasDerivAt_eq_zero e1] at e1

/-- The two sides of a best answer: a highest member is a peak. -/
lemma top_flat (h : Own F S nat inv dens) (hD : FamData F xs cs) {m₀ : M} (hm₀ : m₀ ∈ S) {p₀ : ℝ} (hp₀ : p₀ ∈ Ioc (0 : ℝ) 1) (best : ∀ m ∈ S, ∀ p ∈ Ioc (0 : ℝ) 1, ownLik F dens xs cs (m, p) ≤ ownLik F dens xs cs (m₀, p₀)) :
    FlatPoint F xs cs (nat m₀) (log p₀) := by
  refine limited_share_peak_flat hD (h.onto _ hm₀) (log_nonpos hp₀.1.le hp₀.2) ⟨⟨h.onto _ hm₀, log_nonpos hp₀.1.le hp₀.2⟩, Eventually.of_forall fun q hq => ?_⟩
  have := best _ (h.fro _ hq.1) _ ⟨exp_pos q.2, exp_le_one_iff.mpr hq.2⟩
  rw [h.lik hD (h.fro _ hq.1) (exp_pos _), h.lik hD hm₀ hp₀.1, h.right _ hq.1, log_exp] at this
  exact this

/-- **Theorem 8 (d)** of weibull_direct_late.rst, the share 1. Exact failures and units still running, all of those at `T`; `m₁` is a best answer of the plain fit. With the share 1 it is above every other member, whatever the share, exactly if its chance to fail by `T` is at most
the share of the units that failed. -/
theorem share_one_iff (h : Own F S nat inv dens) (hD : FamData F xs cs) (hcs : cs ≠ []) (hT : ∀ c ∈ cs, c.1 = T) {m₁ : M} (hm₁ : m₁ ∈ S) (best : ∀ m ∈ S, ownLik F dens xs cs (m, 1) ≤ ownLik F dens xs cs (m₁, 1)) :
    (∀ m ∈ S, ∀ p ∈ Ioc (0 : ℝ) 1, (m, p) ≠ (m₁, 1) → ownLik F dens xs cs (m, p) < ownLik F dens xs cs (m₁, 1)) ↔ byAge F dens m₁ T ≤ total xs / (total xs + total cs) := by
  obtain ⟨c0, hc0⟩ := List.exists_mem_of_ne_nil cs hcs
  have hTX : T ∈ F.X := hT c0 hc0 ▸ (hD.running c0 hc0).1
  have hθ := h.onto _ hm₁
  have key := (pull_share hD hcs hT hθ le_rfl).1
  rw [zero_add, ← h.byAge_eq hm₁ hTX] at key
  rw [← key]
  constructor
  · intro top
    obtain ⟨-, s, hs, hs'⟩ := top_flat h hD hm₁ ⟨one_pos, le_rfl⟩ fun m hm p hp => by
      by_cases e : (m, p) = (m₁, 1)
      · rw [e]
      · exact (top m hm p hp e).le
    rw [log_one] at hs
    have e := hs.unique (fam_slope_phi hD hθ le_rfl)
    have : 0 ≤ s := by rcases hs' with r | r <;> [exact r.ge; exact r.1]
    unfold total; linarith
  · intro hW m hm p hp hne
    have flat : FlatPoint F xs cs (nat m₁) 0 := ⟨plain_flat h hD hm₁ best, _, fam_slope_phi hD hθ le_rfl, Or.inr ⟨by unfold total at hW; linarith, rfl⟩⟩
    rw [h.lik hD hm hp.1, h.lik hD hm₁ one_pos, log_one]
    refine limited_share_only_peak hD hcs hθ le_rfl flat (h.onto _ hm) (log_nonpos hp.1.le hp.2) fun e => hne ?_
    have e1 : nat m = nat m₁ := congrArg Prod.fst e
    have e2 : log p = 0 := congrArg Prod.snd e
    rw [← h.left _ hm, ← h.left _ hm₁, e1, ← exp_log hp.1, e2, exp_zero]

/-- **Theorem 8 (d)** of weibull_direct_late.rst, a share below 1. The plain fit expects more failures by `T` than there were. Then a best answer `(m₀, p₀)` has a share below 1, so that `p₀ F(T)` is the share of the units that failed, and its law is above every other for the
failures alone. -/
theorem share_less (h : Own F S nat inv dens) (hD : FamData F xs cs) (hcs : cs ≠ []) (hT : ∀ c ∈ cs, c.1 = T) {m₁ : M} (hm₁ : m₁ ∈ S) (best : ∀ m ∈ S, ownLik F dens xs cs (m, 1) ≤ ownLik F dens xs cs (m₁, 1))
    (h6 : total xs / (total xs + total cs) < byAge F dens m₁ T) {m₀ : M} (hm₀ : m₀ ∈ S) {p₀ : ℝ} (hp₀ : p₀ ∈ Ioc (0 : ℝ) 1) (top : ∀ m ∈ S, ∀ p ∈ Ioc (0 : ℝ) 1, ownLik F dens xs cs (m, p) ≤ ownLik F dens xs cs (m₀, p₀)) :
    p₀ < 1 ∧ p₀ = total xs / (total xs + total cs) / byAge F dens m₀ T ∧ ∀ m ∈ S, m ≠ m₀ → aloneLik F dens xs T m < aloneLik F dens xs T m₀ := by
  obtain ⟨c0, hc0⟩ := List.exists_mem_of_ne_nil cs hcs
  have hTX : T ∈ F.X := hT c0 hc0 ▸ (hD.running c0 hc0).1
  have hθ := h.onto _ hm₀
  have hφ : log p₀ ≤ 0 := log_nonpos hp₀.1.le hp₀.2
  have flat := top_flat h hD hm₀ hp₀ top
  have only : ∀ m ∈ S, ∀ p ∈ Ioc (0 : ℝ) 1, (m, p) ≠ (m₀, p₀) → ownLik F dens xs cs (m, p) < ownLik F dens xs cs (m₀, p₀) := fun m hm p hp hne => by
    rw [h.lik hD hm hp.1, h.lik hD hm₀ hp₀.1]
    refine limited_share_only_peak hD hcs hθ hφ flat (h.onto _ hm) (log_nonpos hp.1.le hp.2) fun e => hne ?_
    have e1 : nat m = nat m₀ := congrArg Prod.fst e
    have e2 : log p = log p₀ := congrArg Prod.snd e
    rw [← h.left _ hm, ← h.left _ hm₀, e1, ← exp_log hp.1, ← exp_log hp₀.1, e2]
  have hlt : p₀ < 1 := by
    refine lt_of_le_of_ne hp₀.2 fun e => ?_
    subst e
    -- the plain fit would be this one
    have same : m₁ = m₀ := by
      by_contra hne
      exact absurd (only m₁ hm₁ 1 hp₀ fun e => hne (congrArg Prod.fst e)) (not_lt.mpr (best m₀ hm₀))
    subst same
    exact absurd ((share_one_iff h hD hcs hT hm₁ best).mp only) (not_le.mpr h6)
  obtain ⟨h1, s, hs, hs'⟩ := flat
  have s0 : s = 0 := by
    rcases hs' with r | ⟨-, r⟩
    · exact r
    · exact absurd r (log_neg hp₀.1 hlt).ne
  have hW : pullSum (runList F cs) (nat m₀) (log p₀) = total xs := by
    have := hs.unique (fam_slope_phi hD hθ hφ)
    unfold total; linarith
  refine ⟨hlt, ?_, fun m hm hne => ?_⟩
  · have e := (pull_share hD hcs hT hθ hφ).2.mp hW
    have b0 : 0 < byAge F dens m₀ T := by rw [h.byAge_eq hm₀ hTX]; exact exp_pos _
    rw [exp_add, exp_log hp₀.1, ← h.byAge_eq hm₀ hTX] at e
    rw [← e]; field_simp
  · rw [← tilt_alone h hD hT hTX hW hm, ← tilt_alone h hD hT hTX hW hm₀]
    exact tilt_top hD hcs hθ hφ hW.le h1 (h.onto _ hm) fun e => hne (by rw [← h.left _ hm, ← h.left _ hm₀, e])

end Surpyval.LimitedSharePlain

#print axioms Surpyval.LimitedSharePlain.share_one_iff
#print axioms Surpyval.LimitedSharePlain.share_less
