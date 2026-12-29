import SurpyvalProofs.OtherMeasuresOffsetShape

/-!
# Spacings: the rule for a best Weibull, LogNormal or LogLogistic with an offset

`docs/proofs/other_measures.rst`, Theorem 12, from the bounds of `OtherMeasuresOffsetShape.lean`: the measure is continuous on the members and the limit laws together, so it has a highest value there; and that is a member's if and only if some member is no worse than the best limit law.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresOffsetBest

open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit Surpyval.FirstPageFamilies Surpyval.OtherMeasuresSpacings
open Surpyval.OtherMeasuresOffsetCurve Surpyval.OtherMeasuresOffsetShape
open Surpyval.OtherMeasuresOffsetRate (FirstKnown)

variable {K : Law} {m t₀ : ℝ} {d : Data}

/-! ## The measure is continuous -/

lemma room_cont (x : ℝ) : Continuous fun q : ℝ × ℝ × ℝ => room m q x := by unfold room; fun_prop

lemma place_cont {q : ℝ × ℝ × ℝ} {x : ℝ} (h : 0 < room m q x) : ContinuousAt (fun q => place m q x) q := by
  have c : ContinuousAt (fun q : ℝ × ℝ × ℝ => bentAge q.2.2 (x - m)) q := ContinuousAt.comp (g := fun s => bentAge s (x - m)) (f := fun q : ℝ × ℝ × ℝ => q.2.2) (bentAge_cont (x - m) h) (by fun_prop)
  unfold place
  exact continuousAt_fst.add ((by fun_prop : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.2.1) q).mul c)

lemma F_cont : Continuous K.F := continuous_iff_continuousAt.2 fun w => (K.hasDerivAt_F w).continuousAt

/-- The chance to have failed is continuous, also where the offset is at the age. -/
lemma cdf_cont {q : ℝ × ℝ × ℝ} (hq : q ∈ Laws m t₀) (x : ℝ) : ContinuousAt (fun q => cdf K m q x) q := by
  have rc := (room_cont (m := m) x).continuousAt (x := q)
  rcases lt_trichotomy (room m q x) 0 with h | h | h
  · refine (continuousAt_const (y := (0:ℝ))).congr ?_
    filter_upwards [rc.eventually_lt_const h] with p hp
    simp [cdf, hp.not_gt]
  · -- at the offset
    have s0 : 0 < q.2.2 := hq.2.1.lt_of_ne fun e => by unfold room at h; rw [← e] at h; simp at h
    have e0 : cdf K m q x = 0 := by simp [cdf, h]
    rw [ContinuousAt, e0]
    have t : Tendsto (fun p => K.F (place m p x)) (𝓝[{p | 0 < room m p x}] q) (𝓝 0) := by
      refine K.tendsto_F.comp ?_
      have l : Tendsto (fun p : ℝ × ℝ × ℝ => log (room m p x)) (𝓝[{p | 0 < room m p x}] q) atBot := by
        refine tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨?_, eventually_mem_nhdsWithin⟩)
        have := rc.tendsto.mono_left (nhdsWithin_le_nhds (s := {p | 0 < room m p x})); rwa [h] at this
      have r : Tendsto (fun p : ℝ × ℝ × ℝ => p.2.1 / p.2.2) (𝓝[{p | 0 < room m p x}] q) (𝓝 (q.2.1 / q.2.2)) :=
        ((by fun_prop : ContinuousAt (fun p : ℝ × ℝ × ℝ => p.2.1) q).div (by fun_prop : ContinuousAt (fun p : ℝ × ℝ × ℝ => p.2.2) q) s0.ne').tendsto.mono_left nhdsWithin_le_nhds
      have a : Tendsto (fun p : ℝ × ℝ × ℝ => p.1) (𝓝[{p | 0 < room m p x}] q) (𝓝 q.1) := continuousAt_fst.tendsto.mono_left nhdsWithin_le_nhds
      refine (a.add_atBot (r.pos_mul_atBot (div_pos hq.1 s0) l)).congr' ?_
      filter_upwards [nhdsWithin_le_nhds ((by fun_prop : ContinuousAt (fun p : ℝ × ℝ × ℝ => p.2.2) q).eventually_const_lt s0)] with p hp
      show _ = p.1 + p.2.1 * bentAge p.2.2 (x - m)
      rw [bentAge_log hp]; unfold room; ring
    refine tendsto_order.2 ⟨fun a ha => .of_forall fun p => ha.trans_le (cdf_range p x).1, fun a ha => ?_⟩
    filter_upwards [eventually_nhdsWithin_iff.1 (t.eventually_lt_const ha)] with p hp
    unfold cdf; split_ifs with c
    · exact hp c
    · exact ha
  · refine ((F_cont (K := K)).continuousAt.comp (place_cont h)).congr ?_
    filter_upwards [rc.eventually_const_lt h] with p hp
    simp [cdf, hp]

lemma value_cont (ht : FirstKnown d t₀) {u : Units} (hu : u ∈ madeUp d) : ContinuousOn (value K m u.seen) (Laws m t₀) := by
  intro q hq
  refine ContinuousAt.continuousWithinAt ?_
  have lo : ∀ j, t₀ ≤ d.x j := fun j => ht.before.trans (d.ordered.monotone (Fin.zero_le j))
  have by' : ∀ x, t₀ ≤ x → ContinuousAt (value K m (.failedBy x)) q := fun x hx =>
    ContinuousAt.log (cdf_cont hq x) (by show cdf K m q x ≠ 0; rw [cdf_eq hq hx]; exact (K.F_pos _).ne')
  have run : ∀ x, ContinuousAt (value K m (.running x)) q := fun x =>
    ContinuousAt.log (continuousAt_const.sub (cdf_cont hq x)) (sub_pos.2 (cdf_range q x).2).ne'
  rcases (mem_madeUp d).1 hu with rfl | rfl | ⟨j, rfl⟩ | ⟨j, rfl, -⟩ | ⟨c, rfl⟩
  · exact by' _ (lo 0)
  · exact run _
  · refine ContinuousAt.log ((cdf_cont hq _).sub (cdf_cont hq _)) ?_
    show cdf K m q _ - cdf K m q _ ≠ 0
    rw [cdf_eq hq (lo _), cdf_eq hq (lo _)]
    exact (sub_pos.2 (K.F_strictMono (place_lt hq (lo _) (d.ordered Fin.castSucc_lt_succ)))).ne'
  · have r := room_pos hq (lo j)
    have c : ContinuousAt (fun q => pdf K m q (d.x j)) q := by
      have g : ContinuousAt (fun q => K.phi (place m q (d.x j)) * (q.2.1 / room m q (d.x j))) q :=
        (K.cont_phi.continuousAt.comp (place_cont r)).mul ((by fun_prop : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.2.1) q).div (room_cont _).continuousAt r.ne')
      refine g.congr ?_
      filter_upwards [(room_cont (m := m) (d.x j)).continuousAt.eventually_const_lt r] with p hp
      simp [pdf, hp]
    exact ContinuousAt.log c (by show pdf K m q (d.x j) ≠ 0; rw [pdf_eq hq (lo j)]; exact (mul_pos (exp_pos _) (div_pos hq.1 r)).ne')
  · simp only [censored]
    split_ifs with h
    · exact run _
    · exact by' _ (ht.found c (by simpa using h))

lemma height_cont (ht : FirstKnown d t₀) : ContinuousOn (height K m d) (Laws m t₀) := by
  have k : ∀ rows : List Units, (∀ u ∈ rows, u ∈ madeUp d) → ContinuousOn (fun q => (rows.map fun u => u.n * value K m u.seen q).sum) (Laws m t₀) := fun rows => by
    induction rows with
    | nil => intro _; simpa using continuousOn_const
    | cons u l ih =>
      intro h
      simp only [List.map_cons, List.sum_cons]
      exact ((value_cont ht (h u (by simp))).const_mul _).add (ih fun v hv => h v (by simp [hv]))
  exact (k _ fun _ h => h).congr fun q _ => height_rows q

/-- Members and limit laws together have a best one. -/
lemma one_is_highest (ht : FirstKnown d t₀) (hc : Clear d t₀) (hm : t₀ < m) (hi : ∃ i : Fin d.k, t₀ < d.x i.castSucc) {q₀ : ℝ × ℝ × ℝ} (h0 : q₀ ∈ Laws m t₀) :
    ∃ q, Highest (height K m d) (Laws m t₀) q := by
  obtain ⟨B, hB, sub, box⟩ := in_a_box (K := K) ht hc hm hi (height K m d q₀)
  exact GeneralBest.exists_highest_of_bounded hB sub ((height_cont ht).mono sub) h0 box

/-! ## Members and limit laws, in the package's parameters -/

/-- The measure of a member with the offset `γ`, the place `mu` and the spread `sigma` of the log. -/
noncomputable def moved (D : Family) (d : Data) (γ mu sigma : ℝ) : ℝ := OtherMeasuresOffsetNone.measure D d γ mu sigma

/-- The measure of a limit law: the same law of the age itself. -/
noncomputable def limit (D : Family) (d : Data) (mu sigma : ℝ) : ℝ := d.measure ((⟨D.law, false⟩ : Family).ff mu sigma) ((⟨D.law, false⟩ : Family).df mu sigma)

variable {D : Family}

lemma member_height (hD : D.logs = true) {γ mu sigma : ℝ} (hg : γ < m) (hs : 0 < sigma) :
    moved D d γ mu sigma = height D.law m d (-mu / sigma - log (1 / (m - γ)) / sigma, 1 / (m - γ) / sigma, 1 / (m - γ)) := by
  have g0 := sub_pos.2 hg
  set s := 1 / (m - γ) with hs'
  have s0 : 0 < s := one_div_pos.2 g0
  have eg : m - 1 / s = γ := by rw [hs', one_div_one_div]; ring
  have rm : ∀ x, room m (-mu / sigma - log s / sigma, s / sigma, s) x = s * (x - γ) := fun x => by
    unfold room; rw [← eg]; field_simp; ring
  have rp : ∀ x, 0 < room m (-mu / sigma - log s / sigma, s / sigma, s) x ↔ γ < x := fun x => by
    rw [rm]; constructor
    · intro h; exact sub_pos.1 (pos_of_mul_pos_right h s0.le)
    · intro h; exact mul_pos s0 (sub_pos.2 h)
  have pl : ∀ x, γ < x → place m (-mu / sigma - log s / sigma, s / sigma, s) x = (log (x - γ) - mu) / sigma := fun x h => by
    have := (bentAge_offset (m := m) (x := x) s0 (by rw [eg]; exact h)).2
    unfold place; simp only; rw [this, eg]; field_simp; ring
  unfold moved OtherMeasuresOffsetNone.measure height
  congr 1
  · funext x
    unfold OtherMeasuresOffsetNone.F cdf
    by_cases h : γ < x
    · rw [ite_eq_left h, ite_eq_left ((rp x).2 h), pl x h]; simp [Family.ff, Family.line, hD]
    · rw [ite_eq_right h, ite_eq_right (fun c => h ((rp x).1 c))]
  · funext x
    unfold OtherMeasuresOffsetNone.f pdf
    by_cases h : γ < x
    · have p := sub_pos.2 h
      rw [ite_eq_left h, ite_eq_left ((rp x).2 h), pl x h, rm]
      simp only [Family.df, Family.line, Family.dline, hD, ite_true]
      field_simp
    · rw [ite_eq_right h, ite_eq_right (fun c => h ((rp x).1 c))]

lemma limit_height {mu sigma : ℝ} (hs : 0 < sigma) : limit D d mu sigma = height D.law m d ((m - mu) / sigma, 1 / sigma, 0) := by
  have rm : ∀ x, room m ((m - mu) / sigma, 1 / sigma, 0) x = 1 := fun x => by simp [room]
  have pl : ∀ x, place m ((m - mu) / sigma, 1 / sigma, 0) x = (x - mu) / sigma := fun x => by
    unfold place; simp only [bentAge_zero]; field_simp; ring
  unfold limit height
  congr 1
  · funext x; simp only [cdf, rm, pl, one_pos, ite_true, Family.ff, Family.line]; simp
  · funext x; simp only [pdf, rm, pl, one_pos, ite_true, Family.df, Family.line, Family.dline]; simp; ring

/-- Every law of the set is one or the other. -/
lemma law_is {q : ℝ × ℝ × ℝ} (hq : q ∈ Laws m t₀) (hm : t₀ < m) (hD : D.logs = true) :
    (0 < q.2.2 ∧ ∃ γ mu sigma, γ < t₀ ∧ 0 < sigma ∧ height D.law m d q = moved D d γ mu sigma) ∨ (q.2.2 = 0 ∧ ∃ mu sigma, 0 < sigma ∧ height D.law m d q = limit D d mu sigma) := by
  obtain ⟨a, b, s⟩ := q
  obtain ⟨b0, s0, r⟩ := hq
  simp only at b0 s0 r ⊢
  rcases s0.eq_or_lt with e | e
  · subst e
    refine Or.inr ⟨rfl, m - a / b, 1 / b, by positivity, ?_⟩
    rw [limit_height (m := m) (by positivity)]
    congr 1
    refine Prod.ext ?_ (Prod.ext ?_ rfl) <;> simp only <;> field_simp <;> ring
  · refine Or.inl ⟨e, m - 1 / s, -(a * (s / b)) - log s, s / b, ?_, by positivity, ?_⟩
    · have : 1 + s * (t₀ - m) = s * (t₀ - (m - 1 / s)) := by field_simp; ring
      unfold room at r; simp only at r; rw [this] at r
      exact sub_pos.1 (pos_of_mul_pos_right r e.le)
    · rw [member_height (m := m) hD (by have : 0 < 1 / s := by positivity
                                        linarith) (by positivity)]
      have es : 1 / (m - (m - 1 / s)) = s := by rw [sub_sub_cancel, one_div_one_div]
      rw [es]
      congr 1
      refine Prod.ext ?_ (Prod.ext ?_ rfl) <;> simp only <;> field_simp <;> ring

/-- A best limit law. -/
def BestLimit (D : Family) (d : Data) (mu₀ sigma₀ : ℝ) : Prop := 0 < sigma₀ ∧ ∀ mu sigma, 0 < sigma → limit D d mu sigma ≤ limit D d mu₀ sigma₀

/-- A best answer: a member with its offset before `t₀` that no such member is above. -/
def BestMember (D : Family) (d : Data) (t₀ : ℝ) : Prop := ∃ γ mu sigma, γ < t₀ ∧ 0 < sigma ∧ ∀ γ' mu' sigma', γ' < t₀ → 0 < sigma' → moved D d γ' mu' sigma' ≤ moved D d γ mu sigma

/-- Members come as near as we like to a limit law, from its own `a` and `b`. -/
lemma members_near (ht : FirstKnown d t₀) (hm : t₀ < m) {mu sigma : ℝ} (hs : 0 < sigma) :
    Tendsto (fun s => height K m d ((m - mu) / sigma, 1 / sigma, s)) (𝓝[>] 0) (𝓝 (height K m d ((m - mu) / sigma, 1 / sigma, 0))) ∧ ∀ᶠ s in 𝓝[>] (0:ℝ), ((m - mu) / sigma, 1 / sigma, s) ∈ Laws m t₀ := by
  have c : Continuous fun s : ℝ => (((m - mu) / sigma, 1 / sigma, s) : ℝ × ℝ × ℝ) := by fun_prop
  have h0 : (((m - mu) / sigma, 1 / sigma, 0) : ℝ × ℝ × ℝ) ∈ Laws m t₀ := ⟨by positivity, le_rfl, by simp [room]⟩
  have ev : ∀ᶠ s in 𝓝[>] (0:ℝ), (((m - mu) / sigma, 1 / sigma, s) : ℝ × ℝ × ℝ) ∈ Laws m t₀ := by
    have r : ContinuousAt (fun s : ℝ => 1 + s * (t₀ - m)) 0 := by fun_prop
    filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (r.eventually_const_lt (show (0:ℝ) < 1 + 0 * (t₀ - m) by simp))] with s h1 h2
    exact ⟨by positivity, le_of_lt h1, h2⟩
  refine ⟨((height_cont ht) _ h0).tendsto.comp (tendsto_nhdsWithin_iff.2 ⟨c.continuousAt.tendsto.mono_left nhdsWithin_le_nhds, ev⟩), ev⟩

/-- **Theorem 12** of other_measures.rst. Let the case of Theorem 11 not hold, and let there be three different ages among those of the failures and `t₀`, two of them of failures. Then a Weibull, LogNormal or LogLogistic with an offset has a best answer by spacings if and only if some member is no worse than the best limit law. -/
theorem offset_best_iff (hD : D.logs = true) (ht : FirstKnown d t₀) (hc : Clear d t₀) (h3 : (1 ≤ d.k ∧ t₀ < d.x 0) ∨ 2 ≤ d.k) {mu₀ sigma₀ : ℝ} (h0 : BestLimit D d mu₀ sigma₀) :
    BestMember D d t₀ ↔ ∃ γ mu sigma, γ < t₀ ∧ 0 < sigma ∧ limit D d mu₀ sigma₀ ≤ moved D d γ mu sigma := by
  set m := t₀ + 1
  have hm : t₀ < m := by simp only [m]; linarith
  have hi : ∃ i : Fin d.k, t₀ < d.x i.castSucc := by
    rcases h3 with ⟨h, h'⟩ | h
    · exact ⟨⟨0, h⟩, h'⟩
    · exact ⟨⟨1, h⟩, ht.before.trans_lt (d.ordered (by rw [Fin.lt_def]; simp))⟩
  constructor
  · rintro ⟨γ, mu, sigma, hg, hs, best⟩
    refine ⟨γ, mu, sigma, hg, hs, ?_⟩
    rw [limit_height (m := m) h0.1]
    obtain ⟨t, ev⟩ := members_near (K := D.law) ht hm (mu := mu₀) h0.1
    refine le_of_tendsto t ?_
    filter_upwards [ev, self_mem_nhdsWithin] with s hs' (s0 : 0 < s)
    rcases law_is (D := D) (d := d) hs' hm hD with ⟨-, γ', mu', sigma', h1, h2, e⟩ | ⟨h, -⟩
    · rw [e]; exact best _ _ _ h1 h2
    · exact absurd h s0.ne'
  · rintro ⟨γ, mu, sigma, hg, hs, h⟩
    have q0 : (((m - mu₀) / sigma₀, 1 / sigma₀, 0) : ℝ × ℝ × ℝ) ∈ Laws m t₀ := ⟨by have := h0.1; positivity, le_rfl, by simp [room]⟩
    obtain ⟨q, hq, top⟩ := one_is_highest (K := D.law) ht hc hm hi q0
    have all : ∀ γ' mu' sigma', γ' < t₀ → 0 < sigma' → moved D d γ' mu' sigma' ≤ height D.law m d q := fun γ' mu' sigma' h1 h2 => by
      have g0 : 0 < m - γ' := by linarith
      rw [member_height (m := m) hD (by linarith) h2]
      refine top _ ⟨by positivity, by positivity, ?_⟩
      have : room m (-mu' / sigma' - log (1 / (m - γ')) / sigma', 1 / (m - γ') / sigma', 1 / (m - γ')) t₀ = (t₀ - γ') / (m - γ') := by unfold room; simp only; field_simp; ring
      rw [this]; exact div_pos (sub_pos.2 h1) g0
    rcases law_is (D := D) (d := d) hq hm hD with ⟨-, γ', mu', sigma', h1, h2, e⟩ | ⟨-, mu', sigma', h2, e⟩
    · exact ⟨γ', mu', sigma', h1, h2, fun _ _ _ a b => (all _ _ _ a b).trans e.le⟩
    · exact ⟨γ, mu, sigma, hg, hs, fun _ _ _ a b => (all _ _ _ a b).trans (e.le.trans ((h0.2 _ _ h2).trans h))⟩

/-- After Theorem 12, what is enough: if the measure rises in `s` from the best limit law, with its `a` and `b` held, there is a best answer. -/
theorem offset_best_of_slope (hD : D.logs = true) (ht : FirstKnown d t₀) (hc : Clear d t₀) (h3 : (1 ≤ d.k ∧ t₀ < d.x 0) ∨ 2 ≤ d.k) {mu₀ sigma₀ : ℝ} (h0 : BestLimit D d mu₀ sigma₀) (hm : t₀ < m) {g : ℝ}
    (hg : HasDerivWithinAt (fun s => height D.law m d ((m - mu₀) / sigma₀, 1 / sigma₀, s)) g (Ioi 0) 0) (g0 : 0 < g) : BestMember D d t₀ := by
  refine (offset_best_iff hD ht hc h3 h0).2 ?_
  have ev := (hasDerivWithinAt_iff_tendsto_slope' (by simp : (0:ℝ) ∉ Ioi 0)).1 hg |>.eventually_const_lt g0
  obtain ⟨s, h1, h2, s0⟩ := (ev.and ((members_near (K := D.law) ht hm (mu := mu₀) h0.1).2.and self_mem_nhdsWithin)).exists
  have s0' : 0 < s := s0
  rw [slope_def_field, sub_zero, div_pos_iff_of_pos_right s0'] at h1
  rcases law_is (D := D) (d := d) h2 hm hD with ⟨-, γ, mu, sigma, a, b, e⟩ | ⟨h, -⟩
  · refine ⟨γ, mu, sigma, a, b, ?_⟩
    rw [← e, limit_height (m := m) h0.1]; linarith
  · exact absurd h s0'.ne'

end Surpyval.OtherMeasuresOffsetBest

#print axioms Surpyval.OtherMeasuresOffsetBest.offset_best_iff
#print axioms Surpyval.OtherMeasuresOffsetBest.offset_best_of_slope
