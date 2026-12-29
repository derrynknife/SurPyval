import SurpyvalProofs.CountsWindowNegBinBest

/-!
# Theorem 17: exactly when there is a best NegativeBinomial in windows
-/

open Real Set Filter Topology

namespace Surpyval.CountsWindowNegBinIff

open CountsDefinitions CountsLaws CountsMembers CountsEdges CountsNegBinExists CountsWindows CountsWindowNegBin CountsWindowNegBinBest CountsOneNumber CountsPoisson

variable {rows : List Row}

/-- The likelihoods of the edge laws, and 0. -/
def edgeValues (rows : List Row) : Set EReal := {L | L = ((0 : ℝ) : EReal) ∨ (∃ m, 0 < m ∧ L = ((lik rows (poisson m) : ℝ) : EReal)) ∨ (∃ q, 0 < q ∧ q < 1 ∧ L = ((likOf rows (seriesShare q) : ℝ) : EReal)) ∨
  (∃ a, 0 < a ∧ L = ((likOf rows (ripeShare a) : ℝ) : EReal)) ∨ ∃ w ∈ Icc (0 : ℝ) 1, L = ((likOf rows (cornerShare w) : ℝ) : EReal)}

/-- The chance to fail at the first trial. -/
lemma first_mass {a q : ℝ} (ha : 0 < a) (hq : 0 < q) (hq1 : q < 1) : 1 / mass a q 0 0 ⊤ = exp (a / q * log (1 - q)) := by
  obtain ⟨h1, h2, h3⟩ := memberOf_mem ha hq hq1
  have h := member_chance (negBin_law h1 h2 h3) 0 0 le_rfl ⊤
  rw [chance_all] at h
  simp only [memberOf, sub_sub_cancel, div_mul_cancel₀ _ hq.ne'] at h
  have e : negBin (a / q) (1 - q) 0 = exp (a / q * log (1 - q)) := by
    unfold negBin; rw [Finset.range_zero, Finset.prod_empty, mul_one, rpow_def_of_pos (by linarith), mul_comm]
  rw [e] at h
  exact (eq_div_of_mul_eq (right_ne_zero_of_mul (h ▸ one_ne_zero)) h.symm).symm

lemma to_ereal {X : Type*} {l : Filter X} {f : X → ℝ} {L : ℝ} (h : Tendsto f l (𝓝 L)) : Tendsto (fun x => ((f x : ℝ) : EReal)) l (𝓝 ((L : ℝ) : EReal)) := (continuous_coe_real_ereal.tendsto _).comp h

lemma member_lik (hr : ∀ r ∈ rows, r.Legal) {x : ℝ × ℝ} (hx : x ∈ NegSet) : lik rows (negBin x.1 x.2) = likOf rows (winShare (x.1 * (1 - x.2)) (1 - x.2)) :=
  likOf_congr fun r m => member_share (negBin_law hx.1 hx.2.1 hx.2.2) (hr r m)

lemma member_unit (hr : ∀ r ∈ rows, r.Legal) {x : ℝ × ℝ} (hx : x ∈ NegSet) : ∀ r ∈ rows, 0 ≤ winShare (x.1 * (1 - x.2)) (1 - x.2) r ∧ winShare (x.1 * (1 - x.2)) (1 - x.2) r ≤ 1 := fun r m => by
  have L := negBin_law hx.1 hx.2.1 hx.2.2
  rw [← member_share L (hr r m)]
  exact ⟨(L.share_pos (hr r m)).le, (share_lt_one L (hr r m)).le⟩

/-- What Lemma 1 asks for. -/
lemma window_edges (hr : ∀ r ∈ rows, r.Legal) (h1 : ∃ r ∈ rows, r.e < r.s) (h2 : ∃ r ∈ rows, r.b < r.d) : Edges (fun x : ℝ × ℝ => ((lik rows (negBin x.1 x.2) : ℝ) : EReal)) NegSet (edgeValues rows) := by
  constructor
  · intro x hx
    set A : ℕ → ℝ := fun n => (x n).1 * (1 - (x n).2) with hA
    set Q : ℕ → ℝ := fun n => 1 - (x n).2 with hQ
    have q0 : ∀ n, 0 < Q n ∧ Q n < 1 := fun n => ⟨sub_pos.mpr (hx n).2.2, by have := (hx n).2.1; simp only [hQ]; linarith⟩
    have a0 : ∀ n, 0 < A n := fun n => mul_pos (hx n).1 (q0 n).1
    have val : ∀ n, lik rows (negBin (x n).1 (x n).2) = likOf rows (winShare (A n) (Q n)) := fun n => member_lik hr (hx n)
    by_cases hb : ∃ B : ℝ, ∃ᶠ n in atTop, A n ≤ B
    · -- a part on which `a`, `q` and the chance of the first trial have limits
      obtain ⟨B, hB⟩ := hb
      set T : ℕ → ℝ := fun n => 1 / mass (A n) (Q n) 0 0 ⊤ with hT
      have t0 : ∀ n, T n ∈ Icc (0 : ℝ) 1 := fun n => by
        have := one_le_mass (e := 0) (d := ⊤) (a0 n).le (q0 n).1.le (q0 n).2 le_top
        exact ⟨one_div_nonneg.mpr (by linarith), by rw [hT]; simp only; rw [div_le_one (by linarith)]; exact this⟩
      have bd : Bornology.IsBounded (Icc 0 B ×ˢ (Icc 0 1 ×ˢ Icc 0 1) : Set (ℝ × ℝ × ℝ)) := (Metric.isBounded_Icc _ _).prod ((Metric.isBounded_Icc _ _).prod (Metric.isBounded_Icc _ _))
      obtain ⟨⟨a, q, t⟩, hc, φ, hφ, lim⟩ := tendsto_subseq_of_frequently_bounded (x := fun n => (A n, Q n, T n)) bd (hB.mono fun n hn => ⟨⟨(a0 n).le, hn⟩, ⟨(q0 n).1.le, (q0 n).2.le⟩, t0 n⟩)
      rw [(isClosed_Icc.prod (isClosed_Icc.prod isClosed_Icc)).closure_eq] at hc
      obtain ⟨⟨ha, -⟩, ⟨hq, hq1⟩, ht⟩ := hc
      simp only at ha hq hq1 ht
      have lA : Tendsto (fun n => A (φ n)) atTop (𝓝 a) := (continuous_fst.tendsto _).comp lim
      have lQ : Tendsto (fun n => Q (φ n)) atTop (𝓝 q) := (continuous_fst.tendsto _).comp ((continuous_snd.tendsto _).comp lim)
      have lT : Tendsto (fun n => T (φ n)) atTop (𝓝 t) := (continuous_snd.tendsto _).comp ((continuous_snd.tendsto _).comp lim)
      have eA : ∀ᶠ n in atTop, 0 ≤ A (φ n) := Eventually.of_forall fun n => (a0 _).le
      have eQ : ∀ᶠ n in atTop, 0 ≤ Q (φ n) ∧ Q (φ n) < 1 := Eventually.of_forall fun n => ⟨(q0 _).1.le, (q0 _).2⟩
      have go : ∀ σ : Row → ℝ, (∀ r ∈ rows, Tendsto (fun n => winShare (A (φ n)) (Q (φ n)) r) atTop (𝓝 (σ r))) → ((likOf rows σ : ℝ) : EReal) ∈ edgeValues rows → ∃ L ∈ edgeValues rows, Tendsto ((fun x : ℝ × ℝ => ((lik rows (negBin x.1 x.2) : ℝ) : EReal)) ∘ x ∘ φ) atTop (𝓝 L) := fun σ h m =>
        ⟨_, m, by
          have := to_ereal (likOf_tendsto hr h)
          exact this.congr fun n => by simp only [Function.comp]; rw [val]⟩
      refine ⟨φ, hφ, ?_⟩
      rcases hq1.lt_or_eq with hq1 | rfl
      · -- `q < 1`
        have lim := fun r m => winShare_tendsto lA lQ eA (eQ.mono fun _ h => h.1) ha hq hq1 (hr r m)
        rcases ha.eq_or_lt with rfl | ha
        · right
          rcases hq.eq_or_lt with rfl | hq
          · refine go _ lim (Or.inl ?_)
            obtain ⟨r, m, h⟩ := h1
            rw [likOf_zero hr m (by unfold winShare; rw [mass_zero_zero h, zero_div])]
          · refine go _ lim (Or.inr (Or.inr (Or.inl ⟨q, hq, hq1, ?_⟩)))
            rw [likOf_congr fun r m => (series_eq hq hq1 (hr r m)).symm]
        · rcases hq.eq_or_lt with rfl | hq
          · right
            refine go _ lim (Or.inr (Or.inl ⟨a, ha, ?_⟩))
            rw [lik_eq_likOf, likOf_congr fun r m => poisson_share ha (hr r m)]
          · left
            refine ⟨memberOf a q, memberOf_mem ha hq hq1, ?_⟩
            have l1 := lA.div lQ hq.ne'
            have l2 := lQ.const_sub 1
            have : Tendsto (fun n => (A (φ n) / Q (φ n), 1 - Q (φ n))) atTop (𝓝 (memberOf a q)) := l1.prodMk_nhds l2
            refine this.congr fun n => ?_
            simp only [hA, hQ, Function.comp]
            rw [mul_div_cancel_right₀ _ (q0 (φ n)).1.ne', sub_sub_cancel]
      · -- `q = 1`
        right
        rcases ha.eq_or_lt with rfl | ha
        · exact go _ (fun r m => winShare_to_corner lA lQ eA eQ (w := 1 - t) (by rw [sub_sub_cancel]; exact lT) (hr r m)) (Or.inr (Or.inr (Or.inr (Or.inr ⟨1 - t, ⟨by linarith [ht.2], by linarith [ht.1]⟩, rfl⟩))))
        · exact go _ (fun r m => winShare_to_ripe lA lQ eA eQ ha (hr r m)) (Or.inr (Or.inr (Or.inr (Or.inl ⟨a, ha, rfl⟩))))
    · -- `a` grows without limit
      push Not at hb
      have far : Tendsto A atTop atTop := tendsto_atTop.mpr fun B => (hb B).mono fun n hn => hn.le
      refine ⟨id, strictMono_id, Or.inr ⟨_, Or.inl rfl, ?_⟩⟩
      obtain ⟨r, m, h⟩ := h2
      have := to_ereal (likOf_to_zero hr (G := fun n => winShare (A n) (Q n)) (l := atTop) (Eventually.of_forall fun n => member_unit hr (hx n)) m (winShare_far far (Eventually.of_forall fun n => ⟨(q0 n).1.le, (q0 n).2⟩) (hr r m) h))
      exact this.congr fun n => by simp only [Function.comp, id]; rw [val]
  · -- every edge law is a limit
    have go : ∀ (A Q : ℕ → ℝ) (σ : Row → ℝ), (∀ n, 0 < A n) → (∀ n, 0 < Q n ∧ Q n < 1) → Tendsto (fun n => likOf rows (winShare (A n) (Q n))) atTop (𝓝 (likOf rows σ)) →
        ∃ x : ℕ → ℝ × ℝ, (∀ n, x n ∈ NegSet) ∧ Tendsto ((fun x : ℝ × ℝ => ((lik rows (negBin x.1 x.2) : ℝ) : EReal)) ∘ x) atTop (𝓝 ((likOf rows σ : ℝ) : EReal)) := fun A Q σ h1 h2 h =>
      ⟨fun n => memberOf (A n) (Q n), fun n => memberOf_mem (h1 n) (h2 n).1 (h2 n).2, (to_ereal h).congr fun n => by simp only [Function.comp]; rw [memberOf_lik (h1 n) (h2 n).1 (h2 n).2 hr]⟩
    have ripeQ : (∀ n, 0 < 1 - tiny n ∧ 1 - tiny n < 1) ∧ Tendsto (fun n => 1 - tiny n) atTop (𝓝 1) := ⟨fun n => ⟨by linarith [(tiny_mem n).2], by linarith [(tiny_mem n).1]⟩, by simpa using tiny_tendsto.const_sub 1⟩
    have ev : ∀ {A : ℕ → ℝ}, (∀ n, 0 < A n) → ∀ᶠ n in atTop, 0 ≤ A n := fun h => Eventually.of_forall fun n => (h n).le
    rintro L (rfl | ⟨m, hm, rfl⟩ | ⟨q, hq, hq1, rfl⟩ | ⟨a, ha, rfl⟩ | ⟨w, hw, rfl⟩)
    · have hA : Tendsto (fun n : ℕ => (n : ℝ) + 1) atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
      have hA0 : ∀ n : ℕ, 0 < (n : ℝ) + 1 := fun n => by positivity
      have half : ∀ n : ℕ, (0 : ℝ) < 1 / 2 ∧ (1 / 2 : ℝ) < 1 := fun _ => by norm_num
      obtain ⟨r, m, h⟩ := h2
      have t := likOf_to_zero hr (l := atTop) (G := fun n : ℕ => winShare ((n : ℝ) + 1) (1 / 2)) (Eventually.of_forall fun n r m => by
        have L := negBin_law (memberOf_mem (hA0 n) (half n).1 (half n).2).1 (memberOf_mem (hA0 n) (half n).1 (half n).2).2.1 (memberOf_mem (hA0 n) (half n).1 (half n).2).2.2
        rw [← memberOf_share (hA0 n) (half n).1 (half n).2 (hr r m)]
        exact ⟨(L.share_pos (hr r m)).le, (share_lt_one L (hr r m)).le⟩) m (winShare_far hA (Eventually.of_forall fun n => ⟨(half n).1.le, (half n).2⟩) (hr r m) h)
      have e : likOf rows (fun _ => 0) = 0 := likOf_zero hr m rfl
      rw [← e] at t ⊢
      exact go _ (fun _ => 1 / 2) _ hA0 half t
    · rw [lik_eq_likOf, likOf_congr fun r m => poisson_share hm (hr r m)]
      exact go (fun _ => m) tiny _ (fun _ => hm) tiny_mem (likOf_tendsto hr fun r mr => winShare_tendsto tendsto_const_nhds tiny_tendsto (Eventually.of_forall fun _ => hm.le) (Eventually.of_forall fun n => (tiny_mem n).1.le) hm.le le_rfl zero_lt_one (hr r mr))
    · rw [likOf_congr fun r m => series_eq hq hq1 (hr r m)]
      exact go tiny (fun _ => q) _ (fun n => (tiny_mem n).1) (fun _ => ⟨hq, hq1⟩) (likOf_tendsto hr fun r mr => winShare_tendsto tiny_tendsto tendsto_const_nhds (Eventually.of_forall fun n => (tiny_mem n).1.le) (Eventually.of_forall fun _ => hq.le) le_rfl hq.le hq1 (hr r mr))
    · exact go (fun _ => a) (fun n => 1 - tiny n) _ (fun _ => ha) ripeQ.1 (likOf_tendsto hr fun r mr => winShare_to_ripe tendsto_const_nhds ripeQ.2 (Eventually.of_forall fun _ => ha.le) (Eventually.of_forall fun n => ⟨(ripeQ.1 n).1.le, (ripeQ.1 n).2⟩) ha (hr r mr))
    · -- `1 - q = 1 / (n + 2)`, and `a` such that `(1 - q)^(a / q)` tends to `1 - w`
      set K : ℕ → ℝ := fun n => log ((n : ℝ) + 2) with hK
      have K0 : ∀ n, 0 < K n := fun n => log_pos (by have : (0 : ℝ) ≤ n := Nat.cast_nonneg n; linarith)
      have Kfar : Tendsto K atTop atTop := tendsto_log_atTop.comp (tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop)
      have hT : ∀ n, log (1 - (1 - tiny n)) = -K n := fun n => by rw [sub_sub_cancel]; unfold tiny; rw [one_div, log_inv]
      obtain ⟨c, c0, cz, ct⟩ : ∃ c : ℕ → ℝ, (∀ n, 0 < c n) ∧ Tendsto c atTop (𝓝 0) ∧ Tendsto (fun n => exp (-(c n * K n))) atTop (𝓝 (1 - w)) := by
        rcases hw.2.lt_or_eq with h | rfl
        · have hl : log (1 - w) ≤ 0 := log_nonpos (by linarith) (by linarith [hw.1])
          refine ⟨fun n => -log (1 - w) / K n + 1 / K n / K n, fun n => ?_, ?_, ?_⟩
          · have := K0 n
            have h1 : 0 ≤ -log (1 - w) / K n := div_nonneg (by linarith) this.le
            have h2 : 0 < 1 / K n / K n := by positivity
            linarith
          · have h1 := (tendsto_const_nhds (x := -log (1 - w))).div_atTop Kfar
            have h2 := ((tendsto_const_nhds (x := (1 : ℝ))).div_atTop Kfar).div_atTop Kfar
            simpa using h1.add h2
          · have h2 := (((tendsto_const_nhds (x := (1 : ℝ))).div_atTop Kfar).const_sub (log (1 - w))).rexp
            rw [sub_zero, exp_log (by linarith)] at h2
            refine h2.congr fun n => ?_
            congr 1; have := (K0 n).ne'; field_simp; ring
        · refine ⟨fun n => 1 / √(K n), fun n => by have := sqrt_pos.mpr (K0 n); positivity, (tendsto_const_nhds (x := (1 : ℝ))).div_atTop (tendsto_sqrt_atTop.comp Kfar), ?_⟩
          rw [sub_self]
          have h2 := tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_sqrt_atTop.comp Kfar)
          refine h2.congr fun n => ?_
          simp only [Function.comp]; congr 2
          rw [one_div, inv_mul_eq_div, div_sqrt]
      set A : ℕ → ℝ := fun n => c n * (1 - tiny n) with hA
      have A0 : ∀ n, 0 < A n := fun n => mul_pos (c0 n) (ripeQ.1 n).1
      have Az : Tendsto A atTop (𝓝 0) := by simpa using cz.mul ripeQ.2
      refine go A (fun n => 1 - tiny n) _ A0 ripeQ.1 (likOf_tendsto hr fun r mr => winShare_to_corner Az ripeQ.2 (ev A0) (Eventually.of_forall fun n => ⟨(ripeQ.1 n).1.le, (ripeQ.1 n).2⟩) (ct.congr fun n => ?_) (hr r mr))
      rw [first_mass (A0 n) (ripeQ.1 n).1 (ripeQ.1 n).2, hT, hA, mul_div_cancel_right₀ _ (ripeQ.1 n).1.ne', mul_neg]

/-- **Theorem 17** of counts.rst. Let some row not start at the first number of its window, and some row not end at the last one. There is a best NegativeBinomial exactly if some member is at least as likely, in the same windows, as every one of these edge laws: (a) the Poissons with a mean above 0; (b) if every row seen from the start starts there, the log-series laws; (c) if every row that ends has a window that ends, the laws with `q = 1`; (d) if every row that ends has a window that ends, or is a failure from the start on in a window from there, and no row seen from the start that passed a trial ends, the laws of the corner. -/
theorem negBin_window_best_iff (hr : ∀ r ∈ rows, r.Legal) (h1 : ∃ r ∈ rows, r.s ≠ r.e) (h2 : ∃ r ∈ rows, r.b ≠ r.d) :
    (∃ x, Highest (fun x : ℝ × ℝ => lik rows (negBin x.1 x.2)) NegSet x) ↔ ∃ x ∈ NegSet,
      (∀ m, 0 < m → lik rows (poisson m) ≤ lik rows (negBin x.1 x.2)) ∧
      ((∀ r ∈ rows, r.e = 0 → r.s = 0) → ∀ q, 0 < q → q < 1 → likOf rows (seriesShare q) ≤ lik rows (negBin x.1 x.2)) ∧
      ((∀ r ∈ rows, r.Ends → r.d < ⊤) → ∀ a, 0 < a → likOf rows (ripeShare a) ≤ lik rows (negBin x.1 x.2)) ∧
      ((∀ r ∈ rows, r.Ends → r.d < ⊤ ∨ r.e = 0 ∧ r.s = 0) → (∀ r ∈ rows, r.e = 0 → 0 < r.s → ¬r.Ends) → ∀ w ∈ Icc (0 : ℝ) 1, likOf rows (cornerShare w) ≤ lik rows (negBin x.1 x.2)) := by
  have cont : ContinuousOn (fun x : ℝ × ℝ => ((lik rows (negBin x.1 x.2) : ℝ) : EReal)) NegSet := by
    refine continuous_coe_real_ereal.comp_continuousOn ?_
    intro x hx
    have ev : ∀ᶠ y in 𝓝[NegSet] x, y ∈ NegSet := self_mem_nhdsWithin
    have lA : Tendsto (fun y : ℝ × ℝ => y.1 * (1 - y.2)) (𝓝[NegSet] x) (𝓝 (x.1 * (1 - x.2))) := ((by fun_prop : Continuous fun y : ℝ × ℝ => y.1 * (1 - y.2)).tendsto x).mono_left nhdsWithin_le_nhds
    have lQ : Tendsto (fun y : ℝ × ℝ => 1 - y.2) (𝓝[NegSet] x) (𝓝 (1 - x.2)) := ((by fun_prop : Continuous fun y : ℝ × ℝ => 1 - y.2).tendsto x).mono_left nhdsWithin_le_nhds
    have hq : 0 < 1 - x.2 := sub_pos.mpr hx.2.2
    have t := likOf_tendsto hr fun r m => winShare_tendsto lA lQ (ev.mono fun y hy => (mul_pos hy.1 (sub_pos.mpr hy.2.2)).le) (ev.mono fun y hy => (sub_pos.mpr hy.2.2).le) (mul_pos hx.1 hq).le hq.le (by linarith [hx.2.1]) (hr r m)
    change Tendsto _ _ (𝓝 (lik rows (negBin x.1 x.2)))
    rw [member_lik hr hx]
    exact t.congr' (ev.mono fun y hy => (member_lik hr hy).symm)
  have k1 : ∃ r ∈ rows, r.e < r.s := h1.imp fun r h => ⟨h.1, lt_of_le_of_ne (hr r h.1).start (Ne.symm h.2)⟩
  have k2 : ∃ r ∈ rows, r.b < r.d := h2.imp fun r h => ⟨h.1, lt_of_le_of_ne (hr r h.1).stop h.2⟩
  have key := edges_best_iff cont (window_edges hr k1 k2)
  have left : (∃ x, Highest (fun x : ℝ × ℝ => lik rows (negBin x.1 x.2)) NegSet x) ↔ ∃ x ∈ NegSet, ∀ y ∈ NegSet, ((lik rows (negBin y.1 y.2) : ℝ) : EReal) ≤ ((lik rows (negBin x.1 x.2) : ℝ) : EReal) := by
    simp only [EReal.coe_le_coe_iff]; rfl
  rw [left, key]
  refine exists_congr fun x => and_congr_right fun hx => ?_
  have pos : 0 ≤ lik rows (negBin x.1 x.2) := ((negBin_law hx.1 hx.2.1 hx.2.2).lik_pos hr).le
  constructor
  · intro h
    refine ⟨fun m hm => ?_, fun _ q hq hq1 => ?_, fun _ a ha => ?_, fun _ _ w hw => ?_⟩
    · exact EReal.coe_le_coe_iff.mp (h _ (Or.inr (Or.inl ⟨m, hm, rfl⟩)))
    · exact EReal.coe_le_coe_iff.mp (h _ (Or.inr (Or.inr (Or.inl ⟨q, hq, hq1, rfl⟩))))
    · exact EReal.coe_le_coe_iff.mp (h _ (Or.inr (Or.inr (Or.inr (Or.inl ⟨a, ha, rfl⟩)))))
    · exact EReal.coe_le_coe_iff.mp (h _ (Or.inr (Or.inr (Or.inr (Or.inr ⟨w, hw, rfl⟩)))))
  · rintro ⟨ha, hb, hc, hd⟩ L (rfl | ⟨m, hm, rfl⟩ | ⟨q, hq, hq1, rfl⟩ | ⟨a, ha', rfl⟩ | ⟨w, hw, rfl⟩)
    · exact EReal.coe_le_coe_iff.mpr pos
    · exact EReal.coe_le_coe_iff.mpr (ha m hm)
    · refine EReal.coe_le_coe_iff.mpr ?_
      by_cases c : ∀ r ∈ rows, r.e = 0 → r.s = 0
      · exact hb c q hq hq1
      · push Not at c
        obtain ⟨r, m, he, hs⟩ := c
        rw [likOf_zero hr m (by unfold seriesShare Row.share; rw [ite_eq_left he, chance_neverOr]; simp [hs])]; exact pos
    · refine EReal.coe_le_coe_iff.mpr ?_
      by_cases c : ∀ r ∈ rows, r.Ends → r.d < ⊤
      · exact hc c a ha'
      · push Not at c
        obtain ⟨r, m, he, hd'⟩ := c
        have hd' : r.d = ⊤ := top_le_iff.mp hd'
        have he : r.b ≠ ⊤ := ne_of_lt he
        rw [likOf_zero hr m (by unfold ripeShare heavyShare; simp [hd', he])]; exact pos
    · refine EReal.coe_le_coe_iff.mpr ?_
      by_cases c1 : ∀ r ∈ rows, r.Ends → r.d < ⊤ ∨ r.e = 0 ∧ r.s = 0
      · by_cases c2 : ∀ r ∈ rows, r.e = 0 → 0 < r.s → ¬r.Ends
        · exact hd c1 c2 w hw
        · push Not at c2
          obtain ⟨r, m, he, hs, hb'⟩ := c2
          have hb' : r.b ≠ ⊤ := ne_of_lt hb'
          rw [likOf_zero hr m (by unfold cornerShare Row.share; rw [ite_eq_left he, chance_neverOr, chance_neverOr, chance_neverOr]; simp [hs.ne', hb'])]; exact pos
      · push Not at c1
        obtain ⟨r, m, hb', hd', hs⟩ := c1
        have hd' : r.d = ⊤ := top_le_iff.mp hd'
        have hb' : r.b ≠ ⊤ := ne_of_lt hb'
        rw [likOf_zero hr m (by
          unfold cornerShare heavyShare Row.share
          by_cases he : r.e = 0
          · have hs := hs he
            rw [ite_eq_left he, ite_eq_left hd', chance_neverOr]; simp [hs, hb']
          · simp [he, hd', hb'])]; exact pos

end Surpyval.CountsWindowNegBinIff

#print axioms Surpyval.CountsWindowNegBinIff.negBin_window_best_iff
