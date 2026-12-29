import SurpyvalProofs.SolvedGompertzRight
import SurpyvalProofs.EveryLimit

/-!
# Where all fail at their entry or never

The last part of `docs/proofs/solved_gompertz.rst`, *Whether there is a best answer*: with (D), where the limit `R` (`entryLimit`) is 0, no Gompertz has a log-likelihood of 0 or more and some come as near to 0 as one likes. So
there is no best answer, and `L = 0` (`gomp_none_if_entry`).
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzNone

open SolvedGompertzCurve SolvedGompertzDown SolvedGompertzRight SolvedManyPeaksRows SolvedManyPeaksBest SolvedManyPeaksRate
open TruncatedTouch (split)

variable {rows : List Row}

lemma split_neg {u v : ℝ} (hu : 0 < u) (hv : 0 < v) : split u v < 0 := by
  have h₁ : log (u / (u + v)) < 0 := log_neg (by positivity) (by rw [div_lt_one (by positivity)]; linarith)
  have h₂ : log (v / (u + v)) < 0 := log_neg (by positivity) (by rw [div_lt_one (by positivity)]; linarith)
  unfold split
  nlinarith

/-- What `R = 0` says of the rows. -/
lemma entry_zero (h : ∀ row ∈ rows, row.Legal) (hR : entryLimit rows = 0) :
    (∀ row ∈ rows, ¬Row.LateGone row) ∧ ∀ row ∈ rows, ∀ row' ∈ rows, Row.EntryGone row → Row.StillThere row' → row.l < row'.l := by
  unfold entryLimit at hR
  by_cases h₁ : EntryRuledOut rows
  · rw [ite_eq_left h₁] at hR; exact absurd hR (by simp)
  rw [ite_eq_right h₁] at hR
  refine ⟨fun row hr hl => h₁ (Or.inl ⟨row, hr, hl⟩), fun row hr row' hr' g s => lt_of_le_of_ne (still_only hr' hr h₁ s g) fun e => ?_⟩
  have hc : ∃ c, (∃ row ∈ rows, Row.EntryGone row ∧ row.l = c) ∧ ∃ row ∈ rows, Row.StillThere row ∧ row.l = c := ⟨row.l, ⟨row, hr, g, rfl⟩, row', hr', s, e.symm⟩
  rw [dite_eq_left hc] at hR
  obtain ⟨⟨r₁, m₁, g₁, e₁⟩, r₂, m₂, s₂, e₂⟩ := hc.choose_spec
  have pos : ∀ (E : Row → Prop) [DecidablePred E], (∃ row ∈ rows, E row) → 0 < sumRows rows fun row => if E row then row.n else 0 := fun E _ ⟨r, m, e⟩ => by
    refine sumRows_pos (fun row hr => ?_) ⟨r, m, ?_⟩
    · have := (row.parts (h row hr)).1
      split_ifs <;> linarith
    · rw [ite_eq_left e]; exact (r.parts (h r m)).1
  classical
  have a : 0 < goneAt rows hc.choose := by
    unfold goneAt
    exact pos _ ⟨r₁, m₁, g₁, e₁⟩
  have b : 0 < thereAt rows hc.choose := by
    unfold thereAt
    exact pos _ ⟨r₂, m₂, s₂, e₂⟩
  have := split_neg a b
  rw [← EReal.coe_zero, EReal.coe_eq_coe_iff] at hR
  linarith

/-- No member has 0 or more. -/
lemma entry_below (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (hR : entryLimit rows = 0) (b : ℝ) {k : ℝ} (hk : 0 < k) : gompLogLik rows b k < 0 := by
  have none := (entry_zero h hR).1
  have ex : ∀ row ∈ rows, row.exact = 0 := fun row hr => by
    rcases (row.parts (h row hr)).2.2.2.2.2 with ⟨h₁, h₂, h₃⟩ | ⟨h₁, -⟩
    · exact absurd ⟨h₃, Or.inl h₁⟩ (none row hr)
    · exact h₁
  have hL := flat_rows_legal h b
  have e : gompLogLik rows b k = logLik (rows.map (flat b)) (scaleAt 1 (k / 1)) 1 := by
    rw [gTwo_eq h b hk, gTwo_flat h, inTwo_eq hL one_pos hk]
    have : (sumRows rows fun row => row.n * (row.exact * (b * row.aliveAt))) = 0 := by
      unfold sumRows
      refine List.sum_eq_zero fun y hy => ?_
      obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hy
      rw [ex r hr]; ring
    rw [this, add_zero]
  have ha : 0 < scaleAt 1 (k / 1) := scaleAt_pos (by simpa using hk)
  rw [e]
  have k₂ : logLik (rows.map (flat b)) (scaleAt 1 (k / 1)) 1 < ((rows.map (flat b)).map fun _ => (0:ℝ)).sum := by
    obtain ⟨s, e', ⟨row, hr, hs⟩, -⟩ := hD
    have fx : ∀ r ∈ rows, (flat b r).exact = 0 := fun r hr => by rw [(flat_parts (h r hr) b).2.1]; exact ex r hr
    refine List.sum_lt_sum _ _ (fun r hr => ?_) ⟨flat b row, List.mem_map_of_mem hr, Row.logLik_neg (hL _ (List.mem_map_of_mem hr)) (fx row hr) ?_ ha one_pos⟩
    · obtain ⟨r', hr', rfl⟩ := List.mem_map.mp hr
      refine (Row.le_most (hL _ hr) ha one_pos le_rfl).trans (le_of_eq ?_)
      unfold Row.most; rw [fx r' hr']; ring
    · obtain ⟨e₁, l₁⟩ := hs
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | failedAt x => trivial
      | running x => simp only [Row.start] at e₁; subst e₁; exact ageSize_pos l₁ b
      | failedBy x => simp only [Row.start] at e₁; subst e₁; exact absurd l₁ (lt_irrefl _)
      | failedBetween x y => simp only [Row.start] at e₁; subst e₁; exact Or.inl (ageSize_pos l₁ b)
  simpa [Function.comp_def] using k₂

/-- An age after all entries of the units found failed and before all of those still running. -/
lemma age_between (h : ∀ row ∈ rows, ∀ row' ∈ rows, Row.EntryGone row → Row.StillThere row' → row.l < row'.l) :
    ∃ c, (∀ row ∈ rows, Row.EntryGone row → row.l < c) ∧ ∀ row ∈ rows, Row.StillThere row → c < row.l := by
  have fin : {row | row ∈ rows}.Finite := rows.finite_toSet
  obtain ⟨M, h₁, h₂⟩ : ∃ M, (∀ row ∈ rows, Row.EntryGone row → row.l ≤ M) ∧ ∀ row ∈ rows, Row.StillThere row → M < row.l := by
    by_cases hne : ∃ row ∈ rows, Row.EntryGone row
    · obtain ⟨r, hr, top⟩ := Set.exists_max_image {row | row ∈ rows ∧ Row.EntryGone row} (fun row => row.l) (fin.subset fun _ h => h.1) hne
      exact ⟨r.l, fun row hr' g => top row ⟨hr', g⟩, fun row hr' s => h r hr.1 row hr' hr.2 s⟩
    · obtain ⟨m, hm⟩ := (fin.image fun row => row.l).bddBelow
      refine ⟨m - 1, fun row hr g => absurd ⟨row, hr, g⟩ hne, fun row hr _ => ?_⟩
      have := hm (mem_image_of_mem _ hr)
      linarith
  have ev : ∀ᶠ c in 𝓝[>] M, ∀ row ∈ {row | row ∈ rows}, Row.StillThere row → c < row.l := by
    refine (fin.eventually_all).mpr fun row hr => ?_
    by_cases s : Row.StillThere row
    · filter_upwards [nhdsWithin_le_nhds (gt_mem_nhds (h₂ row hr s))] with c hc _ using hc
    · exact Eventually.of_forall fun c hs => absurd hs s
  obtain ⟨c, hc, hM⟩ := (ev.and self_mem_nhdsWithin).exists
  exact ⟨c, fun row hr g => (h₁ row hr g).trans_lt hM, hc⟩

/-- The hazard over a stretch, on the way to *failure at entry or never*. -/
lemma way_size {c p q B : ℝ} (hB : 0 < B) (hpq : p ≤ q) : B * exp (B * c) * ageSize p q (-B) = exp (-((p - c) * B)) * (1 - exp (-((q - p) * B))) := by
  rw [ageSize_steep hB hpq, show -((p - c) * B) = B * c + -(B * p) by ring, exp_add, show (q - p) * B = B * (q - p) by ring]
  field_simp

lemma gone_away {d : ℝ} (hd : 0 < d) : Tendsto (fun B => exp (-(d * B))) atTop (𝓝 0) :=
  tendsto_exp_neg_atTop_nhds_zero.comp ((tendsto_id.const_mul_atTop hd))

/-- With `R = 0`, along the shapes that fall ever faster, with the rates that put all of the hazard before one age for those found failed and none of it after it, the log-likelihood goes to 0. -/
lemma entry_near (h : ∀ row ∈ rows, row.Legal) (hR : entryLimit rows = 0) :
    ∃ c, Tendsto (fun B => gompLogLik rows (-B) (B * exp (B * c))) atTop (𝓝 0) := by
  obtain ⟨none, order⟩ := entry_zero h hR
  obtain ⟨c, before, after⟩ := age_between order
  refine ⟨c, ?_⟩
  have one : ∀ {d : ℝ}, 0 < d → Tendsto (fun B => 1 - exp (-(d * B))) atTop (𝓝 1) := fun hd => by simpa using (gone_away hd).const_sub 1
  have part : ∀ row ∈ rows, Tendsto (fun B => row.gValue (-B) (B * exp (B * c))) atTop (𝓝 0) := fun row hr => by
    obtain ⟨hn, -, hls, hstop, hlr, hkind⟩ := row.parts (h row hr)
    have no := none row hr
    have f := before row hr
    have g := after row hr
    unfold Row.LateGone at no
    unfold Row.EntryGone at f
    unfold Row.StillThere at g
    rcases hkind with ⟨h₁, -, h₃⟩ | ⟨h₁, hle⟩
    · exact absurd ⟨h₃, Or.inl h₁⟩ no
    unfold Row.gValue
    rw [h₁]
    simp only [zero_mul, zero_sub]
    generalize row.goneBy = q at *
    generalize row.r = r at *
    rcases hls.eq_or_lt with e | lt
    · rw [← e] at hstop f ⊢
      simp only [ageSize_self, mul_zero, neg_zero, zero_add]
      cases q with
      | top =>
        rw [top_le_iff.mp hle]; simp [gEnd_top]
      | coe q =>
        have hq := WithTop.coe_lt_coe.mp hstop
        cases r with
        | top =>
          have hc := f ⟨rfl, rfl, WithTop.coe_ne_top⟩
          simp only [gEnd_top, gEnd_coe, sub_zero]
          have z : Tendsto (fun B => B * exp (B * c) * ageSize row.l q (-B)) atTop atTop := by
            have big : Tendsto (fun B => exp (-((row.l - c) * B))) atTop atTop :=
              tendsto_exp_atTop.comp (by simpa [← neg_mul, neg_sub] using (tendsto_id (α := ℝ) (x := atTop)).const_mul_atTop (show 0 < c - row.l by linarith))
            refine (big.atTop_mul_pos one_pos (one (show 0 < q - row.l by linarith))).congr' ?_
            filter_upwards [eventually_gt_atTop 0] with B hB using (way_size hB hq.le).symm
          have := (((tendsto_exp_neg_atTop_nhds_zero.comp z).const_sub 1).log (by norm_num)).const_mul row.n
          simpa [Function.comp_def] using this
        | coe r =>
          have hqr := WithTop.coe_le_coe.mp hle
          simp only [gEnd_coe]
          have low : Tendsto (fun B => row.n * log (1 - exp (-((q - row.l) * B)))) atTop (𝓝 0) := by
            simpa using ((one (show 0 < q - row.l by linarith)).log one_ne_zero).const_mul row.n
          refine tendsto_of_tendsto_of_tendsto_of_le_of_le' low tendsto_const_nhds ?_ ?_
          · filter_upwards [eventually_gt_atTop 0] with B hB
            refine mul_le_mul_of_nonneg_left ?_ hn.le
            have hk : 0 < B * exp (B * c) := by positivity
            have z₁ := mul_pos hk (ageSize_pos hq (-B))
            have z₂ := mul_pos hk (ageSize_pos (hq.trans_le hqr) (-B))
            have s₀ : 0 < 1 - exp (-((q - row.l) * B)) := by
              have : exp (-((q - row.l) * B)) < 1 := exp_lt_one_iff.mpr (by nlinarith)
              linarith
            have small : (1 - exp (-((q - row.l) * B))) * (B * exp (B * c) * ageSize row.l r (-B)) ≤ B * exp (B * c) * ageSize row.l q (-B) := by
              rw [way_size hB hq.le, way_size hB (hq.trans_le hqr).le]
              have : (1 - exp (-((q - row.l) * B))) * exp (-((row.l - c) * B)) * (1 - exp (-((r - row.l) * B))) ≤ (1 - exp (-((q - row.l) * B))) * exp (-((row.l - c) * B)) * 1 :=
                mul_le_mul_of_nonneg_left (by linarith [exp_pos (-((r - row.l) * B))]) (mul_nonneg s₀.le (exp_pos _).le)
              linarith
            have conc : ∀ {s z : ℝ}, 0 < s → s ≤ 1 → s * (1 - exp (-z)) ≤ 1 - exp (-(s * z)) := fun {s z} hs hs1 => by
              have := convexOn_exp.2 (mem_univ (-z)) (mem_univ 0) hs.le (sub_nonneg.mpr hs1) (by ring)
              simp only [smul_eq_mul, mul_zero, add_zero, exp_zero, mul_one] at this
              rw [show s * -z = -(s * z) by ring] at this
              linarith
            have p₂ : 0 < 1 - exp (-(B * exp (B * c) * ageSize row.l r (-B))) := by linarith [exp_lt_one_iff.mpr (show -(B * exp (B * c) * ageSize row.l r (-B)) < 0 by linarith)]
            rw [le_sub_iff_add_le, ← log_mul s₀.ne' p₂.ne']
            refine log_le_log (mul_pos s₀ p₂) ((conc s₀ (by linarith [exp_pos (-((q - row.l) * B))])).trans ?_)
            linarith [exp_le_exp.mpr (neg_le_neg small)]
          · filter_upwards [eventually_gt_atTop 0] with B hB
            have hk : 0 < B * exp (B * c) := by positivity
            have z₁ := mul_pos hk (ageSize_pos hq (-B))
            refine mul_nonpos_of_nonneg_of_nonpos hn.le (sub_nonpos.mpr (log_le_log (by linarith [exp_lt_one_iff.mpr (show -(B * exp (B * c) * ageSize row.l q (-B)) < 0 by linarith)]) ?_))
            have : ageSize row.l q (-B) ≤ ageSize row.l r (-B) := by rw [ageSize_add hq.le hqr]; linarith [ageSize_nonneg hqr (-B)]
            linarith [exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_left this hk.le))]
    · have hq : q = ⊤ := by by_contra hc; exact no ⟨lt, Or.inr hc⟩
      subst hq
      have hc := g ⟨lt, h₁, rfl⟩
      rw [top_le_iff.mp hle]
      simp only [gEnd_top, add_zero, sub_zero]
      have z : Tendsto (fun B => B * exp (B * c) * ageSize row.l row.aliveAt (-B)) atTop (𝓝 0) := by
        have := (gone_away (show 0 < row.l - c by linarith)).mul (one (show 0 < row.aliveAt - row.l by linarith))
        rw [zero_mul] at this
        refine this.congr' ?_
        filter_upwards [eventually_gt_atTop 0] with B hB using (way_size hB hls).symm
      simpa using z.neg.const_mul row.n
  have all := tendsto_sumRows (c := fun _ => (0:ℝ)) part
  have : (sumRows rows fun _ => (0:ℝ)) = 0 := by simp [sumRows]
  rw [this] at all
  refine all.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with B hB
  exact (gompLogLik_eq h (-B) (by positivity)).symm

/-- **Whether there is a best answer** (solved_gompertz.rst), where `R = 0`: with (D) every Gompertz has a log-likelihood below 0, and 0 is the least upper bound: `L = 0`. So there is none that is best. -/
theorem gomp_none_if_entry (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (hR : entryLimit rows = 0) :
    (∀ b k, 0 < k → gompLogLik rows b k < 0) ∧ IsLUB (gValues rows) 0 ∧ ¬∃ b k, 0 < k ∧ ∀ b' k', 0 < k' → gompLogLik rows b' k' ≤ gompLogLik rows b k := by
  have low := fun b k (hk : 0 < k) => entry_below h hD hR b hk
  obtain ⟨c, lim⟩ := entry_near h hR
  have least : ∀ M, (∀ b k, 0 < k → gompLogLik rows b k ≤ M) → 0 ≤ M := fun M hM => by
    refine le_of_tendsto lim ?_
    filter_upwards [eventually_gt_atTop 0] with B hB using hM _ _ (by positivity)
  refine ⟨low, ⟨?_, fun M hM => least M fun b k hk => hM ⟨b, k, hk, rfl⟩⟩, ?_⟩
  · rintro V ⟨b, k, hk, rfl⟩; exact (low b k hk).le
  · rintro ⟨b, k, hk, top⟩
    exact absurd (least _ top) (not_le.mpr (low b k hk))

end Surpyval.SolvedGompertzNone

#print axioms Surpyval.SolvedGompertzNone.gomp_none_if_entry
