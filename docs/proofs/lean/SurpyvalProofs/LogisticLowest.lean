import SurpyvalProofs.LogisticConvex

/-!
# The solved Logistic: when the sum has a lowest point

Theorem 2 of `docs/proofs/logistic_solved.rst`, for the sum `Looks.G` of `LogisticConvex.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.LS

variable {m J K : Type*} [Fintype m] [Fintype J] [Fintype K] {S : Looks m J K} {θ θ' h : m → ℝ}

/-- A direction, not 0, along which no look rises; with `b` not falling, if some unit failed at a known age or between two. -/
def Looks.Agrees (S : Looks m J K) (h : m → ℝ) : Prop := h ≠ 0 ∧ (S.HasEnd → 0 ≤ S.v ⬝ᵥ h) ∧ ∀ j, 0 ≤ S.r j ⬝ᵥ h

/-- `θ` is a lowest point. -/
def Looks.Lowest (S : Looks m J K) (θ : m → ℝ) : Prop := θ ∈ S.Dom ∧ ∀ θ' ∈ S.Dom, S.G θ ≤ S.G θ'

/-- Along a direction that agrees with every row the sum never rises, so there is no lowest point. -/
theorem Looks.no_lowest_of_agrees (hS : S.Legal) (hd : S.Determined) (hh : S.Agrees h) : ¬ ∃ θ, S.Lowest θ := by
  rintro ⟨θ, hθ, hmin⟩
  obtain ⟨h0, hv, hr⟩ := hh
  have mem : θ + h ∈ S.Dom := fun hE => by rw [dotProduct_add]; linarith [hθ hE, hv hE]
  have le : S.G (θ + h) ≤ S.G θ := by
    refine add_le_add (Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left ?_ (hS.n_pos j).le) (Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left ?_ (hS.w_pos k).le)
    · rw [dotProduct_add]; exact lookVal_anti.antitone (le_add_of_nonneg_right (hr j))
    · by_cases hk : S.e k = .free
      · rw [hk]; exact le_rfl
      · exact End.val_anti (hS.legal k) (fun _ => hθ ⟨k, hk⟩) (by rw [dotProduct_add]; linarith [hv ⟨k, hk⟩])
  -- half the way there is lower than both
  have hne : θ ≠ θ + h := fun e => h0 (by simpa using e.symm)
  have := (S.strictConvexOn_G hS hd).2 hθ mem hne (show (0 : ℝ) < 1 / 2 by norm_num) (show (0 : ℝ) < 1 / 2 by norm_num) (by norm_num)
  have low := hmin _ (S.convex_dom hθ mem (show (0 : ℝ) ≤ 1 / 2 by norm_num) (show (0 : ℝ) ≤ 1 / 2 by norm_num) (by norm_num))
  simp only [smul_eq_mul] at this
  linarith

/-! ## The sum grows in every direction -/

lemma dot_le (v θ : m → ℝ) : |v ⬝ᵥ θ| ≤ (∑ i, |v i|) * ‖θ‖ := by
  rw [Finset.sum_mul]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (norm_le_pi_norm θ i) (abs_nonneg _)

lemma continuous_dot (v : m → ℝ) : Continuous fun θ : m → ℝ => v ⬝ᵥ θ := by unfold dotProduct; fun_prop

/-- An end is never far below 0. -/
lemma End.val_ge {e : End} (he : e.Legal) {b c : ℝ} (hb : e ≠ .free → 0 < b) (hc : 0 < c) : -(c * |b| + |log c|) ≤ e.val b := by
  have n1 : 0 ≤ c * |b| + |log c| := by positivity
  cases e with
  | free => simp only [End.val]; linarith
  | spread =>
    have hb := hb (by simp)
    have h1 := log_le_sub_one_of_pos (mul_pos hc hb)
    rw [log_mul hc.ne' hb.ne'] at h1
    have := neg_abs_le (log c)
    simp only [End.val]; rw [abs_of_pos hb]; linarith
  | gap τ =>
    have hb := hb (by simp)
    have h0 : 0 < τ := he
    have h1 : 0 < exp (-(τ * b)) := exp_pos _
    have h2 : exp (-(τ * b)) < 1 := exp_lt_one_iff.2 (by nlinarith)
    have := log_nonpos (show 0 ≤ 1 - exp (-(τ * b)) by linarith) (by linarith)
    simp only [End.val]; linarith

/-- And it is high near `b = 0`. -/
lemma End.val_near {e : End} (he : e.Legal) (hf : e ≠ .free) : ∃ c > 0, ∀ b > 0, -log (c * b) ≤ e.val b := by
  cases e with
  | free => exact absurd rfl hf
  | spread => exact ⟨1, one_pos, fun b _ => by simp [End.val]⟩
  | gap τ =>
    have h0 : 0 < τ := he
    refine ⟨τ, h0, fun b hb => neg_le_neg (log_le_log ?_ ?_)⟩
    · have : exp (-(τ * b)) < 1 := exp_lt_one_iff.2 (by nlinarith)
      linarith
    · linarith [add_one_le_exp (-(τ * b))]

omit [Fintype K] in
/-- If no direction agrees the looks grow at least in proportion to the distance. -/
lemma Looks.looks_grow (hS : S.Legal) (hno : ¬ ∃ h, S.Agrees h) :
    ∃ c > 0, ∀ θ : m → ℝ, (S.HasEnd → 0 ≤ S.v ⬝ᵥ θ) → c * ‖θ‖ ≤ ∑ j, S.n j * lookVal (S.r j ⬝ᵥ θ) := by
  let A : (m → ℝ) → ℝ := fun h => ∑ j, S.n j * max 0 (-(S.r j ⬝ᵥ h))
  have cA : Continuous A := continuous_finsetSum _ fun j _ => continuous_const.mul (Continuous.max continuous_const (f := fun _ => (0 : ℝ)) (g := fun h => -(S.r j ⬝ᵥ h)) (continuous_dot (S.r j)).neg)
  have A0 : ∀ h, 0 ≤ A h := fun h => Finset.sum_nonneg fun j _ => mul_nonneg (hS.n_pos j).le (le_max_left _ _)
  have Asm : ∀ (a : ℝ) (h : m → ℝ), 0 ≤ a → A (a • h) = a * A h := fun a h ha => by
    simp only [A, Finset.mul_sum, dotProduct_smul, smul_eq_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [show max 0 (-(a * (S.r j ⬝ᵥ h))) = a * max 0 (-(S.r j ⬝ᵥ h)) by rw [mul_max_of_nonneg _ _ ha, mul_zero, mul_neg]]
    ring
  have Ale : ∀ θ, A θ ≤ ∑ j, S.n j * lookVal (S.r j ⬝ᵥ θ) := fun θ =>
    Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (max_le (lookVal_nonneg _) (lookVal_ge _)) (hS.n_pos j).le
  let C : Set (m → ℝ) := Metric.sphere 0 1 ∩ {h | S.HasEnd → 0 ≤ S.v ⬝ᵥ h}
  have hC : IsCompact C := (isCompact_sphere _ _).inter_right (by
    by_cases hE : S.HasEnd
    · simp only [hE, true_imp_iff]; exact isClosed_le continuous_const (continuous_dot _)
    · simp only [hE, false_imp_iff]; exact isClosed_univ)
  have norm : ∀ θ : m → ℝ, θ ≠ 0 → (S.HasEnd → 0 ≤ S.v ⬝ᵥ θ) → ‖θ‖⁻¹ • θ ∈ C := fun θ h0 hE =>
    ⟨by rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (norm_ne_zero_iff.2 h0)],
      fun h' => by rw [dotProduct_smul]; exact mul_nonneg (inv_nonneg.2 (norm_nonneg _)) (hE h')⟩
  rcases C.eq_empty_or_nonempty with hCe | hCn
  · refine ⟨1, one_pos, fun θ hE => ?_⟩
    have : θ = 0 := by by_contra h0; exact (hCe ▸ norm θ h0 hE : _ ∈ (∅ : Set (m → ℝ)))
    rw [this, norm_zero, mul_zero]; exact (A0 0).trans (Ale 0)
  · obtain ⟨u, hu, hmin⟩ := hC.exists_isMinOn hCn cA.continuousOn
    have pos : 0 < A u := by
      refine lt_of_le_of_ne (A0 u) fun e => hno ⟨u, fun h0 => ?_, hu.2, fun j => ?_⟩
      · have := hu.1; rw [h0] at this; simp at this
      · have := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => mul_nonneg (hS.n_pos j).le (le_max_left 0 (-(S.r j ⬝ᵥ u)))).1 e.symm j (Finset.mem_univ j)
        have := (mul_eq_zero.1 this).resolve_left (hS.n_pos j).ne'
        linarith [le_max_right 0 (-(S.r j ⬝ᵥ u))]
    refine ⟨A u, pos, fun θ hE => le_trans ?_ (Ale θ)⟩
    by_cases h0 : θ = 0
    · rw [h0, norm_zero, mul_zero]; exact A0 0
    · have := hmin (norm θ h0 hE)
      simp only [mem_ofPred_eq] at this
      rw [Asm _ _ (inv_nonneg.2 (norm_nonneg _))] at this
      have n0 : 0 < ‖θ‖ := norm_pos_iff.2 h0
      rwa [inv_mul_eq_div, le_div_iff₀ n0] at this

lemma Looks.continuousOn_G (hS : S.Legal) : ContinuousOn S.G S.Dom := by
  refine (continuousOn_finsetSum _ fun j _ => ?_).add (continuousOn_finsetSum _ fun k _ => ?_)
  · refine continuousOn_const.mul (Continuous.continuousOn ?_)
    exact (continuous_iff_continuousAt.2 fun z => (hasDeriv_lookVal z).continuousAt).comp (continuous_dot _)
  · intro θ hθ
    refine (continuousAt_const.mul ?_).continuousWithinAt
    exact ContinuousAt.comp (f := fun θ : m → ℝ => S.v ⬝ᵥ θ) (End.hasDeriv_val (hS.legal k) fun hk => hθ ⟨k, hk⟩).continuousAt (continuous_dot _).continuousAt

/-- **The heart of Theorem 2**: if no direction agrees with every row, the places that are no higher than a given number are a closed and bounded set. -/
theorem Looks.compact_sublevel (hS : S.Legal) (hno : ¬ ∃ h, S.Agrees h) (g : ℝ) : IsCompact {θ | θ ∈ S.Dom ∧ S.G θ ≤ g} := by
  obtain ⟨c, hc, hgrow⟩ := S.looks_grow hS hno
  let B := ∑ i, |S.v i| + 1
  have hB : 0 < B := by have : 0 ≤ ∑ i, |S.v i| := Finset.sum_nonneg fun _ _ => abs_nonneg _
                        simp only [B]; linarith
  let Wt := ∑ k, S.w k
  have hW : 0 ≤ Wt := Finset.sum_nonneg fun k _ => (hS.w_pos k).le
  let ε := c / (2 * (Wt + 1) * B)
  have hε : 0 < ε := by simp only [ε]; positivity
  have vle : ∀ θ, |S.v ⬝ᵥ θ| ≤ B * ‖θ‖ := fun θ => (dot_le _ _).trans (mul_le_mul_of_nonneg_right (by simp only [B]; linarith) (norm_nonneg _))
  -- what the ends take away at the most
  have ends : ∀ θ ∈ S.Dom, ∀ F : Finset K, -(Wt * (ε * (B * ‖θ‖) + |log ε|)) ≤ ∑ k ∈ F, S.w k * (S.e k).val (S.v ⬝ᵥ θ) := fun θ hθ F => by
    have q : 0 ≤ ε * (B * ‖θ‖) + |log ε| := by positivity
    calc -(Wt * (ε * (B * ‖θ‖) + |log ε|)) ≤ -((∑ k ∈ F, S.w k) * (ε * (B * ‖θ‖) + |log ε|)) :=
          neg_le_neg (mul_le_mul_of_nonneg_right (Finset.sum_le_univ_sum_of_nonneg fun k => (hS.w_pos k).le) q)
      _ = ∑ k ∈ F, S.w k * -(ε * (B * ‖θ‖) + |log ε|) := by rw [← Finset.sum_mul]; ring
      _ ≤ _ := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left ((neg_le_neg (add_le_add (mul_le_mul_of_nonneg_left (vle θ) hε.le) le_rfl)).trans
          (End.val_ge (hS.legal k) (fun hk => hθ ⟨k, hk⟩) hε)) (hS.w_pos k).le
  have half : Wt * (ε * B) ≤ c / 2 := by
    have : ε * B * (Wt + 1) = c / 2 := by simp only [ε]; field_simp
    nlinarith [mul_pos hε hB]
  let R := 2 * (g + Wt * |log ε|) / c
  have bound : ∀ θ ∈ S.Dom, S.G θ ≤ g → ‖θ‖ ≤ R := fun θ hθ hg => by
    have h1 := hgrow θ fun hE => (hθ hE).le
    have h2 := ends θ hθ Finset.univ
    have h3 : c * ‖θ‖ - Wt * (ε * (B * ‖θ‖) + |log ε|) ≤ g := by unfold Looks.G at hg; linarith
    have h4 := mul_le_mul_of_nonneg_right half (norm_nonneg θ)
    rw [le_div_iff₀ hc]; nlinarith
  -- and how close to 0 `b` can come
  have low : ∃ δ > 0, ∀ θ ∈ S.Dom, S.G θ ≤ g → S.HasEnd → δ ≤ S.v ⬝ᵥ θ := by
    by_cases hE : S.HasEnd
    · obtain ⟨k, hk⟩ := hE
      obtain ⟨a, ha, hnear⟩ := End.val_near (hS.legal k) hk
      let T := (g + Wt * (ε * (B * R) + |log ε|)) / S.w k
      refine ⟨exp (-T) / a, by positivity, fun θ hθ hg _ => ?_⟩
      have hb := hθ ⟨k, hk⟩
      classical
      have h1 := ends θ hθ (Finset.univ.erase k)
      have h2 : 0 ≤ ∑ j, S.n j * lookVal (S.r j ⬝ᵥ θ) := Finset.sum_nonneg fun j _ => mul_nonneg (hS.n_pos j).le (lookVal_nonneg _)
      have h3 := Finset.add_sum_erase Finset.univ (fun k => S.w k * (S.e k).val (S.v ⬝ᵥ θ)) (Finset.mem_univ k)
      have h4 : Wt * (ε * (B * ‖θ‖) + |log ε|) ≤ Wt * (ε * (B * R) + |log ε|) :=
        mul_le_mul_of_nonneg_left (add_le_add (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (bound θ hθ hg) hB.le) hε.le) le_rfl) hW
      have h5 : (S.e k).val (S.v ⬝ᵥ θ) ≤ T := by
        rw [le_div_iff₀ (hS.w_pos k)]
        unfold Looks.G at hg
        linarith
      have h6 := (hnear _ hb).trans h5
      rw [div_le_iff₀ ha, mul_comm, ← le_log_iff_exp_le (mul_pos ha hb)]
      linarith
    · exact ⟨1, one_pos, fun _ _ _ h' => absurd h' hE⟩
  obtain ⟨δ, hδ, low⟩ := low
  let Q : Set (m → ℝ) := Metric.closedBall 0 R ∩ {θ | S.HasEnd → δ ≤ S.v ⬝ᵥ θ}
  have hQ : IsCompact Q := (isCompact_closedBall _ _).inter_right (by
    by_cases hE : S.HasEnd
    · simp only [hE, true_imp_iff]; exact isClosed_le continuous_const (continuous_dot _)
    · simp only [hE, false_imp_iff]; exact isClosed_univ)
  have hQD : Q ⊆ S.Dom := fun θ hθ hE => hδ.trans_le (hθ.2 hE)
  have e : {θ | θ ∈ S.Dom ∧ S.G θ ≤ g} = Q ∩ S.G ⁻¹' Iic g := by
    ext θ
    exact ⟨fun h' => ⟨⟨mem_closedBall_zero_iff.2 (bound θ h'.1 h'.2), low θ h'.1 h'.2⟩, h'.2⟩, fun h' => ⟨hQD h'.1, h'.2⟩⟩
  rw [e]
  exact hQ.of_isClosed_subset (((S.continuousOn_G hS).mono hQD).preimage_isClosed_of_isClosed hQ.isClosed isClosed_Iic) inter_subset_left

theorem Looks.exists_lowest (hS : S.Legal) (hne : S.Dom.Nonempty) (hno : ¬ ∃ h, S.Agrees h) : ∃ θ, S.Lowest θ := by
  obtain ⟨θ0, h0⟩ := hne
  obtain ⟨θ, hθ, hmin⟩ := (S.compact_sublevel hS hno (S.G θ0)).exists_isMinOn ⟨θ0, h0, le_rfl⟩ ((S.continuousOn_G hS).mono fun _ h' => h'.1)
  refine ⟨θ, hθ.1, fun θ' hθ' => ?_⟩
  rcases le_or_gt (S.G θ') (S.G θ0) with h1 | h1
  · exact hmin ⟨hθ', h1⟩
  · exact hθ.2.trans h1.le

/-- **Theorem 2.** There is a lowest point exactly if no direction agrees with every row; and it is the only one. -/
theorem Looks.lowest_iff (hS : S.Legal) (hd : S.Determined) (hne : S.Dom.Nonempty) : (∃! θ, S.Lowest θ) ↔ ¬ ∃ h, S.Agrees h := by
  constructor
  · rintro ⟨θ, hθ, -⟩ ⟨h, hh⟩; exact S.no_lowest_of_agrees hS hd hh ⟨θ, hθ⟩
  · intro hno
    obtain ⟨θ, hθ⟩ := S.exists_lowest hS hne hno
    exact ⟨θ, hθ, fun θ' hθ' => (S.strictConvexOn_G hS hd).eq_of_isMinOn (fun x hx => hθ'.2 x hx) (fun x hx => hθ.2 x hx) hθ'.1 hθ.1⟩

/-- **Theorem 2 (b).** Units that were only looked at: there is a lowest point on `b > 0` exactly if no direction agrees with every row, of any sign of `b`, and the one lowest point of all has `b > 0`. -/
theorem Looks.lowest_right_iff (hS : S.Legal) (hd : S.Determined) (hE : ¬ S.HasEnd) :
    (∃ θ, 0 < S.v ⬝ᵥ θ ∧ ∀ θ', 0 < S.v ⬝ᵥ θ' → S.G θ ≤ S.G θ') ↔ (¬ ∃ h, S.Agrees h) ∧ ∃ θ, S.Lowest θ ∧ 0 < S.v ⬝ᵥ θ := by
  have all : ∀ θ, θ ∈ S.Dom := fun θ h' => absurd h' hE
  constructor
  · rintro ⟨θ, hb, hmin⟩
    have low : S.Lowest θ := ⟨all θ, fun θ' _ => by
      -- a small way towards `θ'` has `b > 0`
      by_contra hlt
      rw [not_le] at hlt
      obtain ⟨t, t0, t1, ht⟩ : ∃ t : ℝ, 0 < t ∧ t ≤ 1 ∧ 0 < S.v ⬝ᵥ ((1 - t) • θ + t • θ') := by
        have c : Tendsto (fun t : ℝ => S.v ⬝ᵥ ((1 - t) • θ + t • θ')) (𝓝[>] 0) (𝓝 (S.v ⬝ᵥ θ)) := by
          have : Continuous fun t : ℝ => S.v ⬝ᵥ ((1 - t) • θ + t • θ') := (continuous_dot _).comp (by fun_prop)
          have := (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
          simpa using this
        obtain ⟨t, h1, h2, h3⟩ := ((c.eventually (lt_mem_nhds hb)).and (Ioc_mem_nhdsGT one_pos)).exists
        exact ⟨t, h2, h3, h1⟩
      have h1 := (S.convexOn_G hS).2 (all θ) (all θ') (sub_nonneg.2 t1) t0.le (by ring)
      have h2 := hmin _ ht
      simp only [smul_eq_mul] at h1
      nlinarith⟩
    exact ⟨fun ⟨h, hh⟩ => S.no_lowest_of_agrees hS hd hh ⟨θ, low⟩, θ, low, hb⟩
  · rintro ⟨-, θ, hθ, hb⟩; exact ⟨θ, hb, fun θ' _ => hθ.2 θ' (all θ')⟩

end Surpyval.LS
