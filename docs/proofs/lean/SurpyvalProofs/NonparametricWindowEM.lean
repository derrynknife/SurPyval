import SurpyvalProofs.NonparametricOneSided
import SurpyvalProofs.NonparametricExactPeaks

/-!
# The EM with truncation goes to a best answer

Theorem 17 of `docs/proofs/nonparametric.rst`. One step takes the masses `p_k` to `p_k (1 + D_k / M)`, with `M = sum n_i / p(W_i)`.
The likelihood never falls (any supports and windows). If the condition of Theorem 9 holds, and the windows are open on one side
or every support is one piece, it goes to its highest value, and every limit of the masses is a best answer.
-/

open Set Filter Topology Real

namespace Surpyval.NonparametricWindowEM

open Surpyval.NP NonparametricSlopes

set_option linter.unusedSectionVars false

/-! ## Sequences in a compact set -/

section Sequences

variable {X : Type*} [TopologicalSpace X] {K : Set X} {x : ℕ → X}

/-- A sequence that goes to `L` comes back to `L` only. -/
lemma cluster_of_tendsto {a : ℕ → ℝ} {L c : ℝ} (h : Tendsto a atTop (𝓝 L)) (hc : MapClusterPt c atTop a) : c = L := by
  by_contra hne
  obtain ⟨U, V, hU, hV, hcU, hLV, hd⟩ := t2_separation hne
  obtain ⟨t, h1, h2⟩ := ((hc.frequently (hU.mem_nhds hcU)).and_eventually (h (hV.mem_nhds hLV))).exists
  exact (disjoint_left.1 hd) h1 h2

/-- What is so near every place that the sequence comes back to is so from some step on. -/
lemma eventually_of_cluster (hK : IsCompact K) (hx : ∀ t, x t ∈ K) {P : X → Prop} (h : ∀ y ∈ K, MapClusterPt y atTop x → ∀ᶠ z in 𝓝 y, P z) :
    ∀ᶠ t in atTop, P (x t) := by
  by_contra hno
  rw [not_eventually] at hno
  have : NeBot (atTop ⊓ 𝓟 {t | ¬ P (x t)}) := frequently_mem_iff_neBot.1 hno
  obtain ⟨y, hy, hc⟩ := hK.exists_mapClusterPt (f := atTop ⊓ 𝓟 {t | ¬ P (x t)}) (u := x) (by
    rw [le_principal_iff, mem_map]; exact univ_mem' hx)
  have h1 := h y hy (hc.mono inf_le_left)
  have h2 := hc.frequently h1
  rw [frequently_inf_principal] at h2
  obtain ⟨t, h3, h4⟩ := h2.exists
  exact h3 h4

/-- If a continuous function has the value `c` at every place that the sequence comes back to, it goes to `c`. -/
lemma tendsto_of_cluster (hK : IsCompact K) (hx : ∀ t, x t ∈ K) {g : X → ℝ} {c : ℝ} (hg : ∀ y ∈ K, ContinuousAt g y)
    (h : ∀ y ∈ K, MapClusterPt y atTop x → g y = c) : Tendsto (fun t => g (x t)) atTop (𝓝 c) := by
  intro U hU
  exact eventually_of_cluster hK hx (P := fun z => g z ∈ U) fun y hy hc => hg y hy (by rw [h y hy hc]; exact hU)

/-- A sequence of numbers with steps that go to 0, that comes back to finitely many numbers only, comes back to
one only. -/
lemma one_cluster {a : ℕ → ℝ} (hstep : Tendsto (fun t => a (t + 1) - a t) atTop (𝓝 0))
    {F : Set ℝ} (hF : F.Finite) (hc : ∀ c, MapClusterPt c atTop a → c ∈ F) {u v : ℝ} (hu : MapClusterPt u atTop a) (hv : MapClusterPt v atTop a) : u = v := by
  suffices ∀ u v, MapClusterPt u atTop a → MapClusterPt v atTop a → ¬ u < v from
    le_antisymm (not_lt.1 (this v u hv hu)) (not_lt.1 (this u v hu hv))
  intro u v hu hv huv
  -- a number between the two that is not one of them, with room about it
  obtain ⟨w, hw, hwF⟩ := (Ioo_infinite huv).exists_notMem_finite hF
  obtain ⟨d, hd, hball⟩ := Metric.isOpen_iff.1 (hF.isClosed.isOpen_compl.inter isOpen_Ioo) w ⟨hwF, hw⟩
  have near : ∃ᶠ t in atTop, a t ∈ Icc (w - d / 2) (w + d / 2) := by
    rw [frequently_atTop]
    intro T
    obtain ⟨T1, hT1⟩ := eventually_atTop.1 (hstep.eventually (Ioo_mem_nhds (show -(d / 2) < 0 by linarith) (show 0 < d / 2 by linarith)))
    obtain ⟨s, hs, hsw⟩ := frequently_atTop.1 (hu.frequently (gt_mem_nhds hw.1)) (max T T1)
    obtain ⟨r, hr, hrw⟩ := frequently_atTop.1 (hv.frequently (lt_mem_nhds hw.2)) s
    -- the first step after `s` at which it is above `w`
    have hex : ∃ m, w < a (s + m) := ⟨r - s, by rwa [Nat.add_sub_cancel' hr]⟩
    classical
    set m := Nat.find hex with hm
    have hm0 : m ≠ 0 := fun h0 => by have := Nat.find_spec hex; rw [← hm, h0, add_zero] at this; linarith
    obtain ⟨l, hl⟩ := Nat.exists_eq_succ_of_ne_zero hm0
    have h1 : a (s + l) ≤ w := not_lt.1 (Nat.find_min hex (by rw [← hm, hl]; exact Nat.lt_succ_self l))
    have h2 : w < a (s + l + 1) := by have := Nat.find_spec hex; rwa [← hm, hl] at this
    have h3 := hT1 (s + l) (by have := le_max_right T T1; omega)
    exact ⟨s + l, by have := le_max_left T T1; omega, by linarith [h3.2], by linarith⟩
  obtain ⟨c, hcI, hcc⟩ := (isCompact_Icc (a := w - d / 2) (b := w + d / 2)).exists_mapClusterPt_of_frequently near
  have : c ∈ Metric.ball w d := by rw [Metric.mem_ball, Real.dist_eq, abs_lt]; constructor <;> linarith [hcI.1, hcI.2]
  exact (hball this).1 (hc c hcc)

end Sequences

/-! ## One step -/

section Step

variable {ι κ : Type*} [Fintype ι] [Fintype κ] {S W : ι → Set κ} {n : ι → ℝ} {p q : κ → ℝ}

/-- The page's `M`. -/
noncomputable def size (W : ι → Set κ) (n : ι → ℝ) (p : κ → ℝ) : ℝ := ∑ i, n i / massOf p (W i)

/-- One step of the EM with truncation. -/
noncomputable def windowStep (S W : ι → Set κ) (n : ι → ℝ) (p : κ → ℝ) : κ → ℝ := fun k => p k * (1 + pieceSlope S W n p k / size W n p)

lemma size_pos [Nonempty ι] (hn : ∀ i, 0 < n i) (hW : ∀ i, 0 < massOf p (W i)) : 0 < size W n p :=
  Finset.sum_pos (fun i _ => div_pos (hn i) (hW i)) Finset.univ_nonempty

open Classical in
/-- What the step gives, times `M`: a sum over the supports that hold the piece and the windows that do not. -/
lemma size_mul_step [Nonempty ι] (hn : ∀ i, 0 < n i) (hW : ∀ i, 0 < massOf p (W i)) (k : κ) :
    size W n p * windowStep S W n p k = ∑ i, n i * ((if k ∈ S i then p k / massOf p (S i) else 0) + if k ∈ W i then 0 else p k / massOf p (W i)) := by
  have e : size W n p * windowStep S W n p k = p k * (size W n p + pieceSlope S W n p k) := by
    have := (size_pos hn hW).ne'; unfold windowStep; field_simp
  rw [e, size, pieceSlope, add_sub_left_comm, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by split_ifs <;> ring

lemma windowStep_nonneg [Nonempty ι] (hn : ∀ i, 0 < n i) (hp : ∀ k, 0 ≤ p k) (hW : ∀ i, 0 < massOf p (W i)) (k : κ) : 0 ≤ windowStep S W n p k := by
  classical
  have h := size_mul_step (S := S) hn hW k
  have h0 : 0 ≤ size W n p * windowStep S W n p k := by
    rw [h]
    refine Finset.sum_nonneg fun i _ => mul_nonneg (hn i).le (add_nonneg ?_ ?_)
    · split_ifs; exacts [div_nonneg (hp k) (massOf_nonneg hp _), le_rfl]
    · split_ifs; exacts [le_rfl, div_nonneg (hp k) (hW i).le]
  exact nonneg_of_mul_nonneg_right h0 (size_pos hn hW)

/-- A piece with mass, in some support, keeps some. -/
lemma windowStep_pos [Nonempty ι] (hn : ∀ i, 0 < n i) (hp : ∀ k, 0 ≤ p k) (hS : ∀ i, 0 < massOf p (S i)) (hW : ∀ i, 0 < massOf p (W i)) {k : κ}
    (hk : ∃ i, k ∈ S i) (h0 : 0 < p k) : 0 < windowStep S W n p k := by
  classical
  obtain ⟨j, hj⟩ := hk
  refine pos_of_mul_pos_right ?_ (size_pos hn hW).le (a := size W n p)
  rw [size_mul_step hn hW]
  refine Finset.sum_pos' (fun i _ => mul_nonneg (hn i).le (add_nonneg ?_ ?_)) ⟨j, Finset.mem_univ j, ?_⟩
  · split_ifs; exacts [div_nonneg (hp k) (massOf_nonneg hp _), le_rfl]
  · split_ifs; exacts [le_rfl, div_nonneg (hp k) (hW i).le]
  · rw [ite_eq_left hj]
    refine mul_pos (hn j) (add_pos_of_pos_of_nonneg (div_pos h0 (hS j)) ?_)
    split_ifs; exacts [le_rfl, div_nonneg (hp k) (hW j).le]

lemma windowStep_sum [Nonempty ι] (h1 : ∑ k, p k = 1) (hS : ∀ i, 0 < massOf p (S i)) (hW : ∀ i, 0 < massOf p (W i)) :
    ∑ k, windowStep S W n p k = 1 := by
  have : ∀ k, windowStep S W n p k = p k + p k * pieceSlope S W n p k / size W n p := fun k => by unfold windowStep; ring
  simp only [this, Finset.sum_add_distrib, ← Finset.sum_div, sum_mul_slope hS hW, h1, zero_div, add_zero]

/-- `sum_{k in A} p_k log (q_k / p_k)` is at most `p(A) log (q(A) / p(A))` (Jensen). A mass of 0 must stay 0. -/
lemma jensen (hp : ∀ k, 0 ≤ p k) (hq : ∀ k, 0 ≤ q k) (h0 : ∀ k, 0 < p k → 0 < q k) (A : Set κ) (hA : 0 < massOf p A) (hqA : 0 < massOf q A) :
    massOf (fun k => p k * log (q k / p k)) A ≤ massOf p A * log (massOf q A / massOf p A) := by
  classical
  -- `log x ≤ x / c - 1 + log c` at `c = q(A) / p(A)`
  set c := massOf q A / massOf p A with hc
  have c0 : 0 < c := div_pos hqA hA
  have key : massOf (fun k => p k * log (q k / p k)) A ≤ massOf (fun k => q k * c⁻¹ + p k * (log c - 1)) A := by
    refine Finset.sum_le_sum fun k _ => ?_
    split_ifs
    · beta_reduce
      rcases (hp k).eq_or_lt with h | h
      · rw [← h]; simp only [zero_mul, add_zero]; exact mul_nonneg (hq k) (inv_pos.2 c0).le
      · have qk := h0 k h
        have := log_le_sub_one_of_pos (div_pos (div_pos qk h) c0)
        rw [log_div (div_pos qk h).ne' c0.ne'] at this
        have h2 := mul_le_mul_of_nonneg_left this h.le
        have e : p k * (q k / p k / c - 1) = q k * c⁻¹ - p k := by field_simp
        rw [e] at h2; linarith
    · exact le_rfl
  refine key.trans (le_of_eq ?_)
  have e1 : massOf (fun k => q k * c⁻¹ + p k * (log c - 1)) A = massOf q A * c⁻¹ + massOf p A * (log c - 1) := by
    rw [massOf, massOf, massOf, Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun k _ => by split_ifs <;> simp
  have e2 : massOf q A * c⁻¹ = massOf p A := by rw [hc]; field_simp
  rw [e1, e2]; ring

/-- **What a step gains**: at least `M sum p'_k log (p'_k / p_k)`. -/
lemma step_gain [Nonempty ι] (hSW : ∀ i, S i ⊆ W i) (hcov : ∀ k, ∃ i, k ∈ S i) (hn : ∀ i, 0 < n i) (hp : IsMasses p) (hS : ∀ i, 0 < massOf p (S i)) :
    size W n p * ∑ k, windowStep S W n p k * log (windowStep S W n p k / p k) ≤ log (pieceLik S W n (windowStep S W n p)) - log (pieceLik S W n p) := by
  classical
  have hW : ∀ i, 0 < massOf p (W i) := fun i => (hS i).trans_le (massOf_mono hp.1 (hSW i))
  set q := windowStep S W n p with hq_def
  have hq : ∀ k, 0 ≤ q k := windowStep_nonneg hn hp.1 hW
  have h0 : ∀ k, 0 < p k → 0 < q k := fun k hk => windowStep_pos hn hp.1 hS hW (hcov k) hk
  have pos : ∀ A : Set κ, 0 < massOf p A → 0 < massOf q A := fun A hA => by
    obtain ⟨k, hk, hk0⟩ := (massOf_pos hp.1).1 hA; exact (massOf_pos hq).2 ⟨k, hk, h0 k hk0⟩
  have hqS := fun i => pos _ (hS i)
  have hqW := fun i => pos _ (hW i)
  have hq1 : ∑ k, q k = 1 := windowStep_sum hp.2 hS hW
  -- the masses outside a set
  have out : ∀ (r : κ → ℝ) (A : Set κ), massOf r A + massOf r Aᶜ = ∑ k, r k := fun r A => by
    rw [← massOf_univ, massOf_split r (A := univ) (B := A) (C := Aᶜ) (fun k => by simp [em]) fun k hk hk' => hk' hk]
  -- one row
  have row : ∀ i, massOf (fun k => p k * log (q k / p k)) (S i) / massOf p (S i) + massOf (fun k => p k * log (q k / p k)) (W i)ᶜ / massOf p (W i) ≤
      (log (massOf q (S i)) - log (massOf q (W i))) - (log (massOf p (S i)) - log (massOf p (W i))) := fun i => by
    have j1 := jensen hp.1 hq h0 (S i) (hS i) (hqS i)
    rw [log_div (hqS i).ne' (hS i).ne'] at j1
    have k1 : massOf (fun k => p k * log (q k / p k)) (S i) / massOf p (S i) ≤ log (massOf q (S i)) - log (massOf p (S i)) := by
      rw [div_le_iff₀ (hS i)]; linarith
    have k2 : massOf (fun k => p k * log (q k / p k)) (W i)ᶜ / massOf p (W i) ≤ log (massOf p (W i)) - log (massOf q (W i)) := by
      have o1 := out p (W i); have o2 := out q (W i)
      rw [hp.2] at o1; rw [hq1] at o2
      rw [div_le_iff₀ (hW i)]
      -- `log t ≤ t - 1` for the window, and Jensen outside it
      have g1 := log_le_sub_one_of_pos (div_pos (hqW i) (hW i))
      rw [log_div (hqW i).ne' (hW i).ne'] at g1
      have g2 := mul_le_mul_of_nonneg_left g1 (hW i).le
      have e2 : massOf p (W i) * (massOf q (W i) / massOf p (W i) - 1) = massOf q (W i) - massOf p (W i) := by have := (hW i).ne'; field_simp
      rw [e2] at g2
      rcases (massOf_nonneg hp.1 (W i)ᶜ).eq_or_lt with hv | hv
      · have z : massOf (fun k => p k * log (q k / p k)) (W i)ᶜ = 0 := by
          refine Finset.sum_eq_zero fun k _ => ?_
          split_ifs with hk
          · have : p k = 0 := le_antisymm (by rw [hv]; exact le_massOf hp.1 hk) (hp.1 k)
            beta_reduce; rw [this, zero_mul]
          · rfl
        rw [z]
        have : 0 ≤ massOf q (W i)ᶜ := massOf_nonneg hq _
        nlinarith
      · have j2 := jensen hp.1 hq h0 (W i)ᶜ hv (pos _ hv)
        have g3 := log_le_sub_one_of_pos (div_pos (pos _ hv) hv)
        have g4 := mul_le_mul_of_nonneg_left g3 hv.le
        have e4 : massOf p (W i)ᶜ * (massOf q (W i)ᶜ / massOf p (W i)ᶜ - 1) = massOf q (W i)ᶜ - massOf p (W i)ᶜ := by have := hv.ne'; field_simp
        rw [e4] at g4
        linarith
    linarith
  rw [log_pieceLik_sub hqS hqW, log_pieceLik_sub hS hW, ← Finset.sum_sub_distrib]
  have e : size W n p * ∑ k, q k * log (q k / p k) = ∑ i, n i * (massOf (fun k => p k * log (q k / p k)) (S i) / massOf p (S i) +
      massOf (fun k => p k * log (q k / p k)) (W i)ᶜ / massOf p (W i)) := by
    rw [Finset.mul_sum]
    have : ∀ k, size W n p * (q k * log (q k / p k)) = ∑ i, n i * ((if k ∈ S i then p k * log (q k / p k) else 0) / massOf p (S i) +
        (if k ∈ (W i)ᶜ then p k * log (q k / p k) else 0) / massOf p (W i)) := fun k => by
      rw [← mul_assoc, hq_def, size_mul_step hn hW, Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => ?_
      by_cases h1 : k ∈ S i <;> by_cases h2 : k ∈ W i <;> simp [h1, h2] <;> ring
    simp only [this]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.sum_div, ← Finset.sum_div]; unfold massOf; congr!
  rw [e]
  exact Finset.sum_le_sum fun i _ => by rw [← mul_sub]; exact mul_le_mul_of_nonneg_left (row i) (hn i).le

/-- `sum q_k log (q_k / p_k) ≥ 0`, and 0 only if the two are the same. -/
lemma gibbs (hp : IsMasses p) (hq : IsMasses q) (h0 : ∀ k, 0 < q k → 0 < p k) :
    0 ≤ ∑ k, q k * log (q k / p k) ∧ (∑ k, q k * log (q k / p k) = 0 → q = p) := by
  have key : ∀ k, q k - p k ≤ q k * log (q k / p k) ∧ (q k ≠ p k → q k - p k < q k * log (q k / p k)) := fun k => by
    rcases (hq.1 k).eq_or_lt with h | h
    · rw [← h]
      refine ⟨by simpa using hp.1 k, fun hne => ?_⟩
      have := lt_of_le_of_ne (hp.1 k) hne
      simpa using this
    · have pk := h0 k h
      have e : log (q k / p k) = -log (p k / q k) := by rw [← log_inv, inv_div]
      have e2 : q k * (p k / q k - 1) = p k - q k := by field_simp
      refine ⟨?_, fun hne => ?_⟩
      · have := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos pk h)) h.le
        rw [e2] at this; rw [e]; linarith
      · have := mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos (div_pos pk h) (by rw [Ne, div_eq_one_iff_eq h.ne']; exact Ne.symm hne)) h
        rw [e2] at this; rw [e]; linarith
  have z : ∑ k, (q k - p k) = 0 := by rw [Finset.sum_sub_distrib, hq.2, hp.2, sub_self]
  refine ⟨by rw [← z]; exact Finset.sum_le_sum fun k _ => (key k).1, fun h => ?_⟩
  by_contra hne
  obtain ⟨k, hk⟩ := Function.ne_iff.1 hne
  have := Finset.sum_lt_sum (fun k (_ : k ∈ Finset.univ) => (key k).1) ⟨k, Finset.mem_univ k, (key k).2 hk⟩
  rw [z, h] at this; exact lt_irrefl 0 this

lemma windowStep_masses [Nonempty ι] (hSW : ∀ i, S i ⊆ W i) (hn : ∀ i, 0 < n i) (hp : IsMasses p) (hS : ∀ i, 0 < massOf p (S i)) : IsMasses (windowStep S W n p) :=
  have hW : ∀ i, 0 < massOf p (W i) := fun i => (hS i).trans_le (massOf_mono hp.1 (hSW i))
  ⟨windowStep_nonneg hn hp.1 hW, windowStep_sum hp.2 hS hW⟩

/-- **Theorem 17**, first part, for any supports and windows: a step never makes the rows less likely; and if it leaves the
likelihood as it was, it leaves the masses as they were. -/
theorem window_em_never_falls [Nonempty ι] (hSW : ∀ i, S i ⊆ W i) (hcov : ∀ k, ∃ i, k ∈ S i) (hn : ∀ i, 0 < n i) (hp : IsMasses p) (hS : ∀ i, 0 < massOf p (S i)) :
    pieceLik S W n p ≤ pieceLik S W n (windowStep S W n p) ∧ (pieceLik S W n (windowStep S W n p) = pieceLik S W n p → windowStep S W n p = p) := by
  have hW : ∀ i, 0 < massOf p (W i) := fun i => (hS i).trans_le (massOf_mono hp.1 (hSW i))
  have hq := windowStep_masses hSW hn hp hS
  have h0 : ∀ k, 0 < p k → 0 < windowStep S W n p k := fun k hk => windowStep_pos hn hp.1 hS hW (hcov k) hk
  have h1 : ∀ k, 0 < windowStep S W n p k → 0 < p k := fun k hk => by
    refine lt_of_le_of_ne (hp.1 k) fun h => ?_
    rw [windowStep, ← h, zero_mul] at hk; exact lt_irrefl 0 hk
  have gain := step_gain hSW hcov hn hp hS
  have g := gibbs hp hq h1
  have M := size_pos (W := W) hn hW
  have l1 : 0 < pieceLik S W n p := pieceLik_pos hSW hp.1 hS
  have l2 : 0 < pieceLik S W n (windowStep S W n p) := pieceLik_pos hSW hq.1 fun i => by
    obtain ⟨k, hk, hk0⟩ := (massOf_pos hp.1).1 (hS i); exact (massOf_pos hq.1).2 ⟨k, hk, h0 k hk0⟩
  refine ⟨(log_le_log_iff l1 l2).1 (by linarith [mul_nonneg M.le g.1]), fun he => g.2 ?_⟩
  rw [he, sub_self] at gain
  exact le_antisymm (nonpos_of_mul_nonpos_right gain M) g.1

end Step

/-! ## All steps -/

section All

variable {ι κ : Type*} [Fintype ι] [Fintype κ] {S W : ι → Set κ} {n : ι → ℝ} {p q p0 : κ → ℝ}

lemma continuousAt_slope (hS : ∀ i, 0 < massOf p (S i)) (hW : ∀ i, 0 < massOf p (W i)) (k : κ) : ContinuousAt (fun p => pieceSlope S W n p k) p := by
  classical
  have one : ∀ B : ι → Set κ, (∀ i, 0 < massOf p (B i)) → ContinuousAt (fun p => ∑ i, if k ∈ B i then n i / massOf p (B i) else 0) p := fun B hB =>
    tendsto_finsetSum _ fun i _ => by
      split_ifs
      · exact continuousAt_const.div (continuous_massOf (B i)).continuousAt (hB i).ne'
      · exact tendsto_const_nhds
  exact (one S hS).sub (one W hW)

lemma continuousAt_step [Nonempty ι] (hn : ∀ i, 0 < n i) (hS : ∀ i, 0 < massOf p (S i)) (hW : ∀ i, 0 < massOf p (W i)) :
    ContinuousAt (windowStep S W n) p := by
  refine continuousAt_pi.2 fun k => ?_
  have hM : ContinuousAt (size W n) p := tendsto_finsetSum _ fun i _ =>
    continuousAt_const.div (continuous_massOf (W i)).continuousAt (hW i).ne'
  exact (continuous_apply k).continuousAt.mul (continuousAt_const.add ((continuousAt_slope hS hW k).div hM (size_pos hn hW).ne'))

/-- What all masses of the EM have in common, from the first on: they stay in a compact set on which every support has mass, no
piece loses all of its mass, the likelihood rises to a limit, and every place that they come back to is left as it is by a step. -/
structure Path (S W : ι → Set κ) (n : ι → ℝ) (x : ℕ → κ → ℝ) (K : Set (κ → ℝ)) (L : ℝ) : Prop where
  compact : IsCompact K
  mem : ∀ t, x t ∈ K
  masses : ∀ p ∈ K, IsMasses p
  support : ∀ p ∈ K, ∀ i, 0 < massOf p (S i)
  pos : ∀ t k, 0 < x t k
  limit : Tendsto (fun t => pieceLik S W n (x t)) atTop (𝓝 L)
  value : ∀ p ∈ K, MapClusterPt p atTop x → pieceLik S W n p = L
  fixed : ∀ p ∈ K, MapClusterPt p atTop x → windowStep S W n p = p

lemma exists_path [Nonempty ι] (hSW : ∀ i, S i ⊆ W i) (hS : ∀ i, (S i).Nonempty) (hcov : ∀ k, ∃ i, k ∈ S i) (hn : ∀ i, 0 < n i)
    (hA : ∀ A : Set κ, A.Nonempty → ClosedSet S W A → ∀ i, (W i ∩ A).Nonempty) {x : ℕ → κ → ℝ} (hx : ∀ t, x (t + 1) = windowStep S W n (x t))
    (hp0 : IsMasses (x 0)) (h0 : ∀ k, 0 < x 0 k) : ∃ K L, Path S W n x K L := by
  have posS : ∀ p : κ → ℝ, (∀ k, 0 < p k) → ∀ i, 0 < massOf p (S i) := fun p hp i => by
    obtain ⟨k, hk⟩ := hS i; exact (hp k).trans_le (le_massOf (fun k => (hp k).le) hk)
  have posW : ∀ p : κ → ℝ, (∀ k, 0 < p k) → ∀ i, 0 < massOf p (W i) := fun p hp i => (posS p hp i).trans_le (massOf_mono (fun k => (hp k).le) (hSW i))
  have all : ∀ t, IsMasses (x t) ∧ ∀ k, 0 < x t k := fun t => by
    induction t with
    | zero => exact ⟨hp0, h0⟩
    | succ t ih =>
      rw [hx]
      exact ⟨windowStep_masses hSW hn ih.1 (posS _ ih.2), fun k => windowStep_pos hn ih.1.1 (posS _ ih.2) (posW _ ih.2) (hcov k) (ih.2 k)⟩
  have rise : Monotone fun t => pieceLik S W n (x t) := monotone_nat_of_le_succ fun t => by
    simp only [hx]; exact (window_em_never_falls hSW hcov hn (all t).1 (posS _ (all t).2)).1
  have d0 : 0 < pieceLik S W n (x 0) := pieceLik_pos hSW hp0.1 (posS _ h0)
  obtain ⟨hK, -⟩ := level_compact hSW hS hn hA d0
  set K := {p | IsMasses p ∧ (∀ i, 0 < massOf p (W i)) ∧ pieceLik S W n (x 0) ≤ pieceLik S W n p}
  have mem : ∀ t, x t ∈ K := fun t => ⟨(all t).1, posW _ (all t).2, rise (Nat.zero_le t)⟩
  have sup : ∀ p ∈ K, ∀ i, 0 < massOf p (S i) := fun p hp => support_pos hn hp.1.1 (d0.trans_le hp.2.2)
  have bdd : BddAbove (range fun t => pieceLik S W n (x t)) := ⟨1, by
    rintro _ ⟨t, rfl⟩
    exact Finset.prod_le_one₀ (fun i _ => rpow_nonneg (ratio_mem hSW (all t).1.1 i).1 _)
      fun i _ => rpow_le_one (ratio_mem hSW (all t).1.1 i).1 (ratio_mem hSW (all t).1.1 i).2 (hn i).le⟩
  have lim := tendsto_atTop_ciSup rise bdd
  set L := ⨆ t, pieceLik S W n (x t)
  have cl : ∀ p ∈ K, ContinuousAt (pieceLik S W n) p := fun p hp => continuousAt_pieceLik hn hp.2.1
  have val : ∀ p ∈ K, MapClusterPt p atTop x → pieceLik S W n p = L := fun p hp hc =>
    (cluster_of_tendsto lim (hc.continuousAt_comp (cl p hp)))
  refine ⟨K, L, hK, mem, fun p hp => hp.1, sup, fun t => (all t).2, lim, val, fun p hp hc => ?_⟩
  refine (window_em_never_falls hSW hcov hn hp.1 (sup p hp)).2 ?_
  rw [val p hp hc]
  -- the step after comes back to the step of the place
  have h1 : MapClusterPt (windowStep S W n p) atTop fun t => windowStep S W n (x t) := hc.continuousAt_comp (continuousAt_step hn (sup p hp) hp.2.1)
  have cN : ContinuousAt (pieceLik S W n) (windowStep S W n p) := continuousAt_pieceLik hn fun i => by
    have hq := windowStep_masses hSW hn hp.1 (sup p hp)
    obtain ⟨k, hk, hk0⟩ := (massOf_pos hp.1.1).1 (hp.2.1 i)
    exact (massOf_pos hq.1).2 ⟨k, hk, windowStep_pos hn hp.1.1 (sup p hp) hp.2.1 (hcov k) hk0⟩
  have h2 := h1.continuousAt_comp cN
  have lim' : Tendsto (fun t => pieceLik S W n (windowStep S W n (x t))) atTop (𝓝 L) := by
    refine ((tendsto_add_atTop_iff_nat 1).2 lim).congr fun t => ?_
    simp only [hx]
  exact cluster_of_tendsto lim' h2

end All

end Surpyval.NonparametricWindowEM
