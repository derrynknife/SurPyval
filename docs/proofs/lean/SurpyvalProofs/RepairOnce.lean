import SurpyvalProofs.RepairKijimaBest

/-!
# Imperfect repair: Kijima I and II where no item failed twice (`docs/proofs/repair.rst`, Theorem 5)

`firsts` is `G` of the page: the log-likelihood of the items' first gaps alone.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairOnce

open RepairAges RepairRows Rows RepairBest RepairAra RepairNone RepairKijima RepairKijimaBest

variable {ι : Type*} [Fintype ι] {p : ℕ} {S : Rows ι p}

/-- `G` of the page: the log-likelihood of the first gaps alone. -/
noncomputable def firsts (S : Rows ι p) (b : ℝ) (θ : ℝ × (Fin p → ℝ)) : ℝ :=
  (∑ r, if S.fail r then eta S θ r + (b - 1) * log (S.x r) else 0) - ∑ r, if S.d r = 0 then exp (eta S θ r) * (S.x r ^ b / b) else 0

omit [Fintype ι] in
lemma untied_of_once (h : S.Legal) (h2 : ¬Twice S) : ¬S.Tied := by
  rintro ⟨r, hr, hx⟩
  have hd : S.d r = 0 := Nat.eq_zero_of_not_pos fun hd => h2 ⟨r, hr, hd⟩
  have := h.first_pos r
  rw [(h.start r hd).1, hx] at this
  exact lt_irrefl _ this

/-- The likelihood is that of the first gaps less what the later ones take off. -/
lemma logLik_eq_firsts (h : S.Legal) (h2 : ¬Twice S) (q : ℝ) {b : ℝ} (hb : 0 < b) (θ : ℝ × (Fin p → ℝ)) :
    S.logLik q b θ = firsts S b θ - ∑ r, if S.d r = 0 then 0 else exp (eta S θ r) * S.J r q b := by
  have hd : ∀ r, S.fail r = true → S.d r = 0 := fun r hr => Nat.eq_zero_of_not_pos fun hd => h2 ⟨r, hr, hd⟩
  rw [Rows.logLik, firsts, sub_sub, ← sum_add_distrib]
  congr 1
  · refine sum_congr rfl fun r _ => ?_
    split_ifs with hf
    · rw [Rows.u, (h.start r (hd r hf)).2, zero_add]
    · rfl
  · refine sum_congr rfl fun r _ => ?_
    split_ifs with h0
    · rw [Rows.J, Rows.u, (h.start r h0).2, zero_add, zero_rpow hb.ne', sub_zero, add_zero]
    · rw [zero_add]

/-- With a later row the likelihood is below that of the first gaps. -/
lemma logLik_lt_firsts (h : S.Legal) (h2 : ¬Twice S) (h3 : ∃ r, 0 < S.d r) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b)
    (θ : ℝ × (Fin p → ℝ)) : S.logLik q b θ < firsts S b θ := by
  obtain ⟨r, hr⟩ := h3
  rw [logLik_eq_firsts h h2 q hb]
  refine sub_lt_self _ (sum_pos' (fun r _ => ?_) ⟨r, mem_univ _, ?_⟩)
  · split_ifs
    · exact le_rfl
    · exact mul_nonneg (exp_pos _).le (h.J_nonneg r hq hb)
  · rw [ite_eq_right hr.ne']
    exact mul_pos (exp_pos _) (h.J_pos (h.x_pos (untied_of_once h h2) r) hq hb)

/-- **Theorem 5** of repair.rst: with a falling hazard, the older a repair leaves an item the better: the likelihood tends to that of the
first gaps. -/
theorem logLik_tendsto_firsts (h : S.Legal) (h2 : ¬Twice S) {b : ℝ} (hb : 0 < b) (hb1 : b < 1) (θ : ℝ × (Fin p → ℝ)) :
    Tendsto (fun q => S.logLik q b θ) atTop (𝓝 (firsts S b θ)) := by
  simp only [logLik_eq_firsts h h2 _ hb]
  suffices H : Tendsto (fun q => ∑ r, if S.d r = 0 then 0 else exp (eta S θ r) * S.J r q b) atTop (𝓝 0) by
    simpa using H.const_sub (firsts S b θ)
  rw [show 𝓝 (0 : ℝ) = 𝓝 (∑ _r : ι, (0 : ℝ)) by simp]
  refine tendsto_finsetSum _ fun r _ => ?_
  split_ifs with h0
  · exact tendsto_const_nhds
  · have hd : 0 < S.d r := Nat.pos_of_ne_zero h0
    have hv := (h.later r hd).1
    have hx := h.x_pos (untied_of_once h h2) r
    rw [← mul_zero (exp (eta S θ r))]
    refine Tendsto.const_mul _ ?_
    have lim : Tendsto (fun q => S.x r * exp ((b - 1) * log (S.a r * q))) atTop (𝓝 0) := by
      rw [← mul_zero (S.x r)]
      refine Tendsto.const_mul _ (tendsto_exp_atBot.comp ?_)
      exact (tendsto_log_atTop.comp (tendsto_id.const_mul_atTop hv.lead)).const_mul_atTop_of_neg (by linarith)
    refine squeeze_zero' ?_ ?_ lim <;> filter_upwards [eventually_ge_atTop 1] with q hq
    · exact h.J_nonneg r (by linarith) hb
    · have hq0 : 0 < q := by linarith
      obtain ⟨t, h4, -, h5⟩ := exists_J_eq h hx (hv.pos hd hq0) hb
      rw [h5]
      refine mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) hx.le
      have h6 : S.a r * q ≤ t := calc
        S.a r * q ≤ S.a r * q ^ S.d r := mul_le_mul_of_nonneg_left (le_self_pow₀ hq hd.ne') hv.lead.le
        _ ≤ _ := (hv.lead_le hd hq0.le).trans h4.le
      have := log_le_log (mul_pos hv.lead hq0) h6
      nlinarith

lemma firsts_tendsto_one (h : S.Legal) (h2 : ¬Twice S) (θ : ℝ × (Fin p → ℝ)) :
    Tendsto (fun b => firsts S b θ) (𝓝[<] 1) (𝓝 (firsts S 1 θ)) := by
  have hx := h.x_pos (untied_of_once h h2)
  have : ContinuousAt (fun b => firsts S b θ) 1 := by
    unfold firsts
    refine ContinuousAt.sub (tendsto_finsetSum _ fun r _ => ?_) (tendsto_finsetSum _ fun r _ => ?_)
    · split_ifs
      · exact (continuousAt_const.add ((continuousAt_id.sub continuousAt_const).mul continuousAt_const)).tendsto
      · exact tendsto_const_nhds
    · split_ifs
      · exact (continuousAt_const.mul ((continuousAt_const.rpow continuousAt_id (Or.inl (hx r).ne')).div continuousAt_id one_ne_zero)).tendsto
      · exact tendsto_const_nhds
  exact this.tendsto.mono_left nhdsWithin_le_nhds

/-- **Theorem 5** of repair.rst, of rows: where no item failed twice, and some item was watched after its failure, there is a highest
point exactly when the covariates do not separate, one age does not explain the data at `q = 0`, and the renewal process (`q = 0`)
has with some shape of 1 or more a likelihood as high as that of the first gaps at every shape of 1 or less. -/
theorem once_best_iff (h : S.Legal) (h2 : ¬Twice S) (h3 : ∃ r, 0 < S.d r) : S.HasBest (Set.Ici 0) (Set.Ioi 0) ↔
    ¬S.Separates ∧ ¬S.OneAge 0 ∧ ∃ b, 1 ≤ b ∧ ∃ θ, ∀ b', 0 < b' → b' ≤ 1 → ∀ θ', firsts S b' θ' ≤ S.logLik 0 b θ := by
  have K0 : ∀ q ∈ Set.Ici (0 : ℝ), 0 ≤ q := fun q hq => hq
  have ht := untied_of_once h h2
  constructor
  · intro hbest
    refine ⟨fun hs => no_best_of_separates h K0 (fun b hb => hb) hs hbest, fun h1 => ?_, ?_⟩
    · obtain ⟨P, -, hP⟩ := hbest
      have hu : ∀ r, 0 < S.u r 0 := fun r => h.u_pos (h.x_pos ht r) le_rfl
      obtain ⟨b, hb, θ, hlt⟩ := no_ceiling_of_oneAge h le_rfl (fun r _ => hu r) h1 (S.logLik P.1 P.2.1 P.2.2)
      exact absurd (hP (0, b, θ) ((dom_of_untied h ht K0).2 ⟨Set.self_mem_Ici, show (0 : ℝ) < b by linarith⟩)) (not_le.2 hlt)
    · obtain ⟨⟨q, b, θ⟩, hPd, hP⟩ := hbest
      obtain ⟨hq, hb⟩ := (dom_of_untied h ht K0).1 hPd
      -- a shape below 1 is approached by old items
      have below : ∀ b', 0 < b' → b' < 1 → ∀ θ', firsts S b' θ' ≤ S.logLik q b θ := fun b' h4 h5 θ' =>
        le_of_tendsto (logLik_tendsto_firsts h h2 h4 h5 θ') (by
          filter_upwards [eventually_ge_atTop 0] with q' hq'
          exact hP (q', b', θ') ((dom_of_untied h ht K0).2 ⟨hq', h4⟩))
      have upto : ∀ b', 0 < b' → b' ≤ 1 → ∀ θ', firsts S b' θ' ≤ S.logLik q b θ := fun b' h4 h5 θ' => by
        rcases h5.lt_or_eq with h6 | rfl
        · exact below b' h4 h6 θ'
        · exact le_of_tendsto (firsts_tendsto_one h h2 θ') (by
            filter_upwards [Ioo_mem_nhdsLT one_pos] with b' hb'
            exact below b' hb'.1 hb'.2 θ')
      have hb1 : 1 ≤ b := by
        by_contra h4
        exact absurd (upto b hb (not_le.1 h4).le θ) (not_le.2 (logLik_lt_firsts h h2 h3 hq hb θ))
      exact ⟨b, hb1, θ, fun b' h4 h5 θ' => (upto b' h4 h5 θ').trans (perfect_is_best h h2 hq hb1 θ)⟩
  · rintro ⟨hs, h1, b, hb, θ, hB⟩
    have K1 : ∀ q ∈ ({0} : Set ℝ), 0 ≤ q := fun q (hq : q = 0) => hq.ge
    obtain ⟨⟨q₀, b₀, θ₀⟩, h4, h5⟩ := best_on h ht hs isCompact_singleton ⟨0, rfl⟩ K1 fun q (hq : q = 0) => by rw [hq]; exact h1
    obtain ⟨h6, h7⟩ := (dom_of_untied h ht K1).1 h4
    obtain rfl : q₀ = 0 := h6
    refine ⟨(0, b₀, θ₀), (dom_of_untied h ht K0).2 ⟨Set.self_mem_Ici, h7⟩, ?_⟩
    rintro ⟨q', b', θ'⟩ hP'
    obtain ⟨hq', hb'⟩ := (dom_of_untied h ht K0).1 hP'
    have at0 : ∀ b', 0 < b' → ∀ θ', S.logLik 0 b' θ' ≤ S.logLik 0 b₀ θ₀ := fun b' h8 θ' =>
      h5 (0, b', θ') ((dom_of_untied h ht K1).2 ⟨rfl, h8⟩)
    rcases le_total b' 1 with h8 | h8
    · exact (logLik_lt_firsts h h2 h3 hq' hb' θ').le.trans ((hB b' hb' h8 θ').trans (at0 b (by linarith) θ))
    · exact (perfect_is_best h h2 hq' h8 θ').trans (at0 b' hb' θ')

/-- **Theorem 5** of repair.rst: ... then the best repair is perfect, `q = 0`. -/
theorem once_perfect (h : S.Legal) (h2 : ¬Twice S) (h3 : ∃ r, 0 < S.d r) {P : ℝ × ℝ × (ℝ × (Fin p → ℝ))}
    (hPd : P ∈ S.Dom (Set.Ici 0) (Set.Ioi 0))
    (hP : ∀ P' ∈ S.Dom (Set.Ici 0) (Set.Ioi 0), S.logLik P'.1 P'.2.1 P'.2.2 ≤ S.logLik P.1 P.2.1 P.2.2) : P.1 = 0 ∧ 1 < P.2.1 := by
  have K0 : ∀ q ∈ Set.Ici (0 : ℝ), 0 ≤ q := fun q hq => hq
  have ht := untied_of_once h h2
  obtain ⟨q, b, θ⟩ := P
  obtain ⟨hq, hb⟩ := (dom_of_untied h ht K0).1 hPd
  simp only [Set.mem_Ici, Set.mem_Ioi] at hq hb
  have hb1 : 1 < b := by
    by_contra h4
    have lt := logLik_lt_firsts h h2 h3 hq hb θ
    -- some shape a little lower is approached by old items, and is better
    have : ∃ b', 0 < b' ∧ b' < 1 ∧ S.logLik q b θ < firsts S b' θ := by
      rcases (not_lt.1 h4).lt_or_eq with h5 | rfl
      · exact ⟨b, hb, h5, lt⟩
      · obtain ⟨b', h6, h7⟩ := (((firsts_tendsto_one h h2 θ).eventually_const_lt lt).and (Ioo_mem_nhdsLT one_pos)).exists
        exact ⟨b', h7.1, h7.2, h6⟩
    obtain ⟨b', h5, h6, h7⟩ := this
    obtain ⟨q', h8, h9⟩ := (((logLik_tendsto_firsts h h2 h5 h6 θ).eventually_const_lt h7).and (eventually_ge_atTop 0)).exists
    exact absurd (hP (q', b', θ) ((dom_of_untied h ht K0).2 ⟨h9, h5⟩)) (not_le.2 h8)
  refine ⟨?_, hb1⟩
  by_contra h0
  have hq0 : 0 < q := lt_of_le_of_ne hq (Ne.symm h0)
  refine absurd (hP (0, b, θ) ((dom_of_untied h ht K0).2 ⟨Set.self_mem_Ici, hb⟩)) (not_le.2 ?_)
  obtain ⟨r, hr⟩ := h3
  rw [logLik_eq_firsts h h2 q hb, logLik_eq_firsts h h2 0 hb]
  have strict : ∀ r, 0 < S.d r → S.J r 0 b < S.J r q b := fun r hr => by
    have hv := (h.later r hr).1.pos hr hq0
    have hx := h.x_pos ht r
    rw [Rows.J, Rows.J, Rows.u, Rows.u, h.v_zero, zero_add, zero_rpow hb.ne', sub_zero]
    refine div_lt_div_of_pos_right ?_ hb
    have := (strictConvexOn_rpow hb1).2
    -- `x ^ b + v ^ b < (x + v) ^ b`
    have h1 : (S.x r / (S.v r q + S.x r)) ^ b < S.x r / (S.v r q + S.x r) := by
      have h2 : S.x r / (S.v r q + S.x r) < 1 := (div_lt_one (by positivity)).2 (by linarith)
      simpa using rpow_lt_rpow_of_exponent_gt (by positivity) h2 hb1
    have h2 : (S.v r q / (S.v r q + S.x r)) ^ b ≤ S.v r q / (S.v r q + S.x r) := by
      have h2 : S.v r q / (S.v r q + S.x r) ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
      simpa using rpow_le_rpow_of_exponent_ge (by positivity) h2 hb1.le
    rw [div_rpow hx.le (by positivity), div_lt_iff₀ (by positivity)] at h1
    rw [div_rpow hv.le (by positivity), div_le_iff₀ (by positivity)] at h2
    have h3 : S.x r / (S.v r q + S.x r) + S.v r q / (S.v r q + S.x r) = 1 := by field_simp; ring
    have h4 : S.x r / (S.v r q + S.x r) * (S.v r q + S.x r) ^ b + S.v r q / (S.v r q + S.x r) * (S.v r q + S.x r) ^ b =
        (S.v r q + S.x r) ^ b := by rw [← add_mul, h3, one_mul]
    linarith
  refine sub_lt_sub_left (sum_lt_sum (fun r _ => ?_) ⟨r, mem_univ _, ?_⟩) _
  · split_ifs with h0
    · exact le_rfl
    · exact mul_le_mul_of_nonneg_left (strict r (Nat.pos_of_ne_zero h0)).le (exp_pos _).le
  · rw [ite_eq_right hr.ne', ite_eq_right hr.ne']
    exact mul_lt_mul_of_pos_left (strict r hr) (exp_pos _)

/-- **Theorem 5** of repair.rst, what follows it: if the first gaps alone have their best shape at 1 or below, there is no maximum. -/
theorem once_none (h : S.Legal) (h2 : ¬Twice S) (h3 : ∃ r, 0 < S.d r) {b : ℝ} {θ : ℝ × (Fin p → ℝ)} (hb : 0 < b) (hb1 : b ≤ 1)
    (hbest : ∀ b', 0 < b' → ∀ θ', firsts S b' θ' ≤ firsts S b θ) : ¬S.HasBest (Set.Ici 0) (Set.Ioi 0) := fun hS => by
  obtain ⟨-, -, b', h4, θ', h5⟩ := (once_best_iff h h2 h3).1 hS
  have hb' : 0 < b' := by linarith
  linarith [h5 b hb hb1 θ, logLik_lt_firsts h h2 h3 le_rfl hb' θ', hbest b' hb' θ']

variable {κ : Type*} [Fintype κ]

/-- **Theorem 5** of repair.rst: of items under Kijima I or II, none of which failed twice, with any covariates. -/
theorem repair_once_weibull {R : Repair} (hR : R = .kijimaI ∨ R = .kijimaII) {I : κ → Item p} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length)
    (hz : ∀ θ : ℝ × (Fin p → ℝ), (∀ i, θ.1 + (I i).z ⬝ᵥ θ.2 = 0) → θ = 0) (h2 : ¬Twice (ofItems R I))
    (h3 : ∃ r, 0 < (ofItems R I).d r) : (ofItems R I).HasBest (Set.Ici 0) (Set.Ioi 0) ↔ ¬(ofItems R I).Separates ∧
      ¬(ofItems R I).OneAge 0 ∧ ∃ b, 1 ≤ b ∧ ∃ θ, ∀ b', 0 < b' → b' ≤ 1 → ∀ θ', firsts (ofItems R I) b' θ' ≤ (ofItems R I).logLik 0 b θ :=
  once_best_iff (ofItems_legal (by rcases hR with rfl | rfl <;> trivial) hI hf hz) h2 h3

#print axioms repair_once_weibull
#print axioms once_perfect
#print axioms once_none
#print axioms logLik_tendsto_firsts

end Surpyval.RepairOnce
