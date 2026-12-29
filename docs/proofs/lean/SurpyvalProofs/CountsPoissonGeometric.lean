import SurpyvalProofs.CountsLaws
import SurpyvalProofs.CountsPoisson

/-!
# The Poisson and the Geometric

**Theorem 1** of `docs/proofs/counts.rst`, for rows without windows. The Poisson has the mean `m ≥ 0`, the Geometric `0 < p ≤ 1`. At `m = 0` and at `p = 1` every count is 0; both are members.

* (a) `poisson_all_zero`, `geometric_all_zero`; (b) `poisson_none`, `geometric_none`; (c) `poisson_one_best`, `geometric_one_best`.
* The answers without a search: `poisson_mean` for counts seen exactly, `geometric_share` for counts seen exactly and units still running.

`Dial` is what the two have in common: a member for each number of an open set, one more at the end of it, and a climb in another number.
-/

open Real Set Filter Topology

namespace Surpyval.CountsPoissonGeometric

open CountsDefinitions CountsOneNumber CountsPoisson CountsLaws

variable {rows : List Row}

/-- The members `G x`, `x` in `I`, are `f t` with `t = back x`; and `G e` is the law of the count 0. -/
structure Dial (f G : ℝ → ℕ → ℝ) (I : Set ℝ) (e : ℝ) (fwd back : ℝ → ℝ) (d : ℝ → ℝ) : Prop where
  climber : Climber f
  open_ : IsOpen I
  out : e ∉ I
  eq : ∀ t, f t = G (fwd t)
  maps : ∀ t, fwd t ∈ I
  cont : Continuous fwd
  right : ∀ x ∈ I, fwd (back x) = x
  slope : ∀ x ∈ I, HasDerivAt back (d x) x
  slope_ne : ∀ x ∈ I, d x ≠ 0
  zero : G e = neverOr 0
  toEnd : Tendsto fwd atBot (𝓝 e)

variable {f G : ℝ → ℕ → ℝ} {I : Set ℝ} {e : ℝ} {fwd back d : ℝ → ℝ}

lemma Dial.member (h : Dial f G I e fwd back d) {x : ℝ} (hx : x ∈ I) : G x = f (back x) := by rw [h.eq, h.right x hx]

lemma Dial.law (h : Dial f G I e fwd back d) {x : ℝ} (hx : x ∈ I) : Law (G x) := h.member hx ▸ Climber.law h.climber _

lemma Dial.left (h : Dial f G I e fwd back d) (rows : List Row) {t t' : ℝ} (e : fwd t = fwd t') : logLik rows (f t) = logLik rows (f t') := by
  rw [h.eq, h.eq, e]

theorem Dial.all_zero (h : Dial f G I e fwd back d) (hr : PlainRows rows) (hne : rows ≠ []) (hs : ∀ r ∈ rows, ¬r.StartsLate) :
    lik rows (G e) = 1 ∧ ∀ x ∈ I, lik rows (G x) < 1 :=
  ⟨by rw [h.zero, lik_all_zero hr hs], fun _ hx => (h.law hx).lik_lt_one hr hne⟩

theorem Dial.none (h : Dial f G I e fwd back d) (hr : PlainRows rows) (hne : rows ≠ []) (hs : ∀ r ∈ rows, ¬r.Ends) :
    ¬∃ x, Highest (fun x => lik rows (G x)) (insert e I) x := by
  refine none_of_limit (k := atTop) (F := fwd) ?_ (Eventually.of_forall fun t => Or.inr (h.maps t)) ?_
  · rintro x (rfl | hx)
    · obtain ⟨r, m⟩ := List.exists_mem_of_ne_nil _ hne
      have hb : r.b = ⊤ := by simpa [Row.Ends] using hs r m
      have := tells_plain hr m
      rw [hb] at this
      show lik rows (G x) < 1
      rw [h.zero, lik_zero_of_late hr m (by simpa [Row.StartsLate] using this)]; exact one_pos
    · exact (h.law hx).lik_lt_one hr hne
  · rw [← lik_never hr hs]
    refine lik_tendsto hr fun y => ?_
    have := h.climber.far y
    simp only [h.eq] at this
    simpa [neverOr] using this

theorem Dial.one_best (h : Dial f G I e fwd back d) (hr : PlainRows rows) (he : EndsAndStarts rows) :
    ∃ x₀ ∈ I, (∀ x ∈ insert e I, x ≠ x₀ → lik rows (G x) < lik rows (G x₀)) ∧ (∀ x ∈ I, deriv (fun x => logLik rows (G x)) x = 0 ↔ x = x₀) ∧
      ∀ x, IsTopOf (fun x => lik rows (G x)) (insert e I) x → x = x₀ := by
  obtain ⟨t₀, -, h2, h3, h4⟩ := climber_one_best h.climber hr he
  have only : ∀ t, fwd t = fwd t₀ → t = t₀ := fun t ht => by
    by_contra hne
    exact (h3 t hne).ne (h.left rows ht)
  have at_ : ∀ x ∈ I, back x = t₀ ↔ x = fwd t₀ := fun x hx => ⟨fun hb => by rw [← hb, h.right x hx], fun hb => only _ (by rw [h.right x hx, hb])⟩
  obtain ⟨-, r2, m2, e2⟩ := he
  have end0 : lik rows (G e) = 0 := by rw [h.zero, lik_zero_of_late hr m2 e2]
  refine ⟨fwd t₀, h.maps _, ?_, fun x hx => ?_, fun x ht => ?_⟩
  · rintro x (rfl | hx) hne
    · rw [end0]; exact (h.law (h.maps _)).lik_pos hr.legal
    · refine lik_lt_of_log (h.law hx) (h.law (h.maps _)) hr.legal ?_
      rw [h.member hx, ← h.eq]
      exact h3 _ fun hb => hne ((at_ x hx).1 hb)
  · have h1 : HasDerivAt (fun x => logLik rows (G x)) (totalSlope rows f (back x) * d x) x := by
      refine ((total_deriv h.climber hr (back x)).comp x (h.slope x hx)).congr_of_eventuallyEq ?_
      filter_upwards [h.open_.mem_nhds hx] with z hz
      simp only [Function.comp, h.member hz]
    rw [h1.deriv, mul_eq_zero, or_iff_left (h.slope_ne x hx), h2, at_ x hx]
  · obtain ⟨hx, hev⟩ := ht
    rcases hx with rfl | hx
    · -- next to the end the likelihood is above 0
      exfalso
      have hlim : Tendsto fwd atBot (𝓝 x) := h.toEnd
      obtain ⟨t, ht⟩ := (hlim.eventually hev).exists
      have this : lik rows (G (fwd t)) ≤ lik rows (G x) := ht (Or.inr (h.maps t))
      rw [end0] at this
      exact absurd ((h.law (h.maps t)).lik_pos hr.legal) (not_lt.2 this)
    · refine (at_ x hx).1 (h4 _ ⟨mem_univ _, ?_⟩)
      have hc : Tendsto fwd (𝓝 (back x)) (𝓝 x) := by simpa [h.right x hx] using h.cont.tendsto (back x)
      filter_upwards [hc.eventually hev] with t ht _
      have this : lik rows (G (fwd t)) ≤ lik rows (G x) := ht (Or.inr (h.maps t))
      have l1 := (h.law (h.maps t))
      show logLik rows (f t) ≤ logLik rows (f (back x))
      rw [h.eq t, ← h.member hx, ← l1.log_lik hr.legal, ← (h.law hx).log_lik hr.legal]
      exact log_le_log (l1.lik_pos hr.legal) this

/-! ## The Poisson -/

lemma poisson_zero_mean : poisson 0 = neverOr 0 := by
  ext y; cases y <;> simp [poisson, neverOr]

lemma poisson_dial : Dial (fun t => poisson (exp t)) poisson (Ioi 0) 0 exp log (fun x => x⁻¹) where
  climber := poisson_climber
  open_ := isOpen_Ioi
  out := by simp
  eq _ := rfl
  maps t := exp_pos t
  cont := continuous_exp
  right _ hx := exp_log hx
  slope _ hx := hasDerivAt_log (ne_of_gt hx)
  slope_ne _ hx := inv_ne_zero (ne_of_gt hx)
  zero := poisson_zero_mean
  toEnd := tendsto_exp_atBot

lemma ioi_ici : insert (0:ℝ) (Ioi 0) = Ici 0 := insert_Ioi

/-- **Theorem 1 (a)** of counts.rst, the Poisson. If no row starts late, the mean 0 makes the data certain, and every other mean is less likely. -/
theorem poisson_all_zero (hr : PlainRows rows) (hne : rows ≠ []) (hs : ∀ r ∈ rows, ¬r.StartsLate) : lik rows (poisson 0) = 1 ∧ ∀ m, 0 < m → lik rows (poisson m) < 1 :=
  poisson_dial.all_zero hr hne hs

/-- **Theorem 1 (b)** of counts.rst, the Poisson. If no row ends, there is no best mean. -/
theorem poisson_none (hr : PlainRows rows) (hne : rows ≠ []) (hs : ∀ r ∈ rows, ¬r.Ends) : ¬∃ m, Highest (fun m => lik rows (poisson m)) (Ici 0) m := by
  rw [← ioi_ici]; exact poisson_dial.none hr hne hs

/-- **Theorem 1 (c)** of counts.rst, the Poisson. If some row ends and some starts late, exactly one mean is best. It is above 0; it is the only one at which the slope is 0; and there is no other top. -/
theorem poisson_one_best (hr : PlainRows rows) (he : EndsAndStarts rows) :
    ∃ m₀, 0 < m₀ ∧ (∀ m, 0 ≤ m → m ≠ m₀ → lik rows (poisson m) < lik rows (poisson m₀)) ∧ (∀ m, 0 < m → (deriv (fun m => logLik rows (poisson m)) m = 0 ↔ m = m₀)) ∧
      ∀ m, IsTopOf (fun m => lik rows (poisson m)) (Ici 0) m → m = m₀ := by
  obtain ⟨m, h1, h2, h3, h4⟩ := poisson_dial.one_best hr he
  rw [ioi_ici] at h2 h4
  exact ⟨m, h1, h2, h3, h4⟩

/-! ## The Geometric -/

lemma negBin_one (p : ℝ) : negBin 1 p = geometric p := by
  ext y
  rw [negBin_eq_front, geometric, rpow_one]
  have : front 1 y = 1 := Finset.prod_eq_one fun j _ => by
    have : (j:ℝ) + 1 ≠ 0 := by positivity
    field_simp; ring
  rw [this]; ring

lemma geometric_one : geometric 1 = neverOr 0 := by
  ext y; cases y <;> simp [geometric, neverOr]

lemma geometric_dial : Dial (fun t => negBin 1 (atOdds t)) geometric (Ioo 0 1) 1 atOdds (fun p => log ((1 - p) / p)) (fun p => -(p * (1 - p))⁻¹) where
  climber := negBin_climber one_pos
  open_ := isOpen_Ioo
  out := by simp
  eq _ := negBin_one _
  maps t := ⟨atOdds_pos t, atOdds_lt_one t⟩
  cont := continuous_iff_continuousAt.2 fun t => (atOdds_deriv t).continuousAt
  right _ hx := atOdds_log hx.1 hx.2
  slope p hp := by
    have h0 := hp.1.ne'
    have h1 : 1 - p ≠ 0 := (sub_pos.2 hp.2).ne'
    refine ((((hasDerivAt_id p).const_sub 1).div (hasDerivAt_id p) h0).log (div_ne_zero h1 h0)).congr_deriv ?_
    simp only [id, Pi.div_apply]; field_simp; ring
  slope_ne p hp := neg_ne_zero.2 (inv_ne_zero (mul_ne_zero hp.1.ne' (sub_pos.2 hp.2).ne'))
  zero := geometric_one
  toEnd := by
    show Tendsto (fun t => (1 + exp t)⁻¹) atBot (𝓝 1)
    simpa using (tendsto_exp_atBot.const_add 1).inv₀ (by norm_num)

lemma ioo_ioc : insert (1:ℝ) (Ioo 0 1) = Ioc 0 1 := insert_right_Ioo one_pos

/-- **Theorem 1 (a)** of counts.rst, the Geometric. If no row starts late, `p = 1` makes the data certain, and every other `p` is less likely. -/
theorem geometric_all_zero (hr : PlainRows rows) (hne : rows ≠ []) (hs : ∀ r ∈ rows, ¬r.StartsLate) : lik rows (geometric 1) = 1 ∧ ∀ p ∈ Ioo (0:ℝ) 1, lik rows (geometric p) < 1 :=
  geometric_dial.all_zero hr hne hs

/-- **Theorem 1 (b)** of counts.rst, the Geometric. If no row ends, there is no best `p`. -/
theorem geometric_none (hr : PlainRows rows) (hne : rows ≠ []) (hs : ∀ r ∈ rows, ¬r.Ends) : ¬∃ p, Highest (fun p => lik rows (geometric p)) (Ioc 0 1) p := by
  rw [← ioo_ioc]; exact geometric_dial.none hr hne hs

/-- **Theorem 1 (c)** of counts.rst, the Geometric. If some row ends and some starts late, exactly one `p` is best. It is below 1; it is the only one at which the slope is 0; and there is no other top. -/
theorem geometric_one_best (hr : PlainRows rows) (he : EndsAndStarts rows) :
    ∃ p₀ ∈ Ioo (0:ℝ) 1, (∀ p ∈ Ioc (0:ℝ) 1, p ≠ p₀ → lik rows (geometric p) < lik rows (geometric p₀)) ∧ (∀ p ∈ Ioo (0:ℝ) 1, deriv (fun p => logLik rows (geometric p)) p = 0 ↔ p = p₀) ∧
      ∀ p, IsTopOf (fun p => lik rows (geometric p)) (Ioc 0 1) p → p = p₀ := by
  have := geometric_dial.one_best hr he
  rwa [ioo_ioc] at this

/-! ## Without a search -/

/-- Every count is seen exactly. -/
def AllSeen (rows : List Row) : Prop := ∀ r ∈ rows, r.b = r.s

/-- The units. -/
noncomputable def units (rows : List Row) : ℝ := (rows.map fun r => r.n).sum

/-- The trials survived. -/
noncomputable def survived (rows : List Row) : ℝ := (rows.map fun r => r.n * (r.s:ℝ)).sum

/-- The units seen to fail. -/
noncomputable def failed (rows : List Row) : ℝ := (rows.map fun r => if r.b = ⊤ then 0 else r.n).sum

/-- A sum over the rows of a linear thing is linear. -/
lemma sum_linear (k : List Row) (a b : ℝ) (u v : Row → ℝ) : (k.map fun r => a * u r + b * v r).sum = a * (k.map u).sum + b * (k.map v).sum := by
  induction k with
  | nil => simp
  | cons r k ih => simp only [List.map_cons, List.sum_cons, ih]; ring

lemma poisson_slope_seen (hr : PlainRows rows) (hs : AllSeen rows) (t : ℝ) : totalSlope rows (fun t => poisson (exp t)) t = survived rows - units rows * exp t := by
  have e : ∀ r ∈ rows, r.n * logSlope (fun t => poisson (exp t)) r.s r.b t = 1 * (r.n * (r.s:ℝ)) + (-exp t) * r.n := by
    intro r m
    rw [hs r m]
    have h1 := poisson_climber.pos t r.s
    have h2 : (r.s + 1 : ℝ) * poisson (exp t) (r.s + 1) = exp t * poisson (exp t) r.s := by
      unfold poisson; rw [Nat.factorial_succ]
      have : (r.s.factorial : ℝ) ≠ 0 := by positivity
      have : (r.s : ℝ) + 1 ≠ 0 := by positivity
      push_cast; field_simp; ring
    unfold logSlope
    show r.n * ((r.s * poisson (exp t) r.s - (r.s + 1) * poisson (exp t) (r.s + 1)) / _) = _
    rw [h2, chance_coe, Finset.Icc_self, Finset.sum_singleton]
    field_simp; ring
  unfold totalSlope
  rw [List.map_congr_left e, sum_linear]; unfold survived units; ring

/-- With every count seen exactly, and one of them above 0, the best mean of the Poisson is the mean of the counts. -/
theorem poisson_mean (hr : PlainRows rows) (hs : AllSeen rows) (h1 : ∃ r ∈ rows, r.StartsLate) :
    0 < survived rows / units rows ∧ ∀ m, 0 ≤ m → m ≠ survived rows / units rows → lik rows (poisson m) < lik rows (poisson (survived rows / units rows)) := by
  obtain ⟨r, m, hl⟩ := h1
  have he : EndsAndStarts rows := ⟨⟨r, m, by rw [Row.Ends, hs r m]; exact ENat.natCast_lt_top _⟩, r, m, hl⟩
  have hu : 0 < units rows := List.sum_pos _ (by simpa using fun r m => (hr.legal r m).weight) (by simpa using List.ne_nil_of_mem m)
  have hv : 0 < survived rows := by
    have h0 : 0 < r.n * (r.s:ℝ) := mul_pos (hr.legal r m).weight (by exact_mod_cast hl)
    have := List.sum_lt_sum (l := rows) (f := fun _ => (0:ℝ)) (g := fun r => r.n * (r.s:ℝ)) (fun r m => mul_nonneg (hr.legal r m).weight.le (by positivity)) ⟨r, m, h0⟩
    simpa [survived] using this
  have hq := div_pos hv hu
  obtain ⟨m₀, -, h2, h3, -⟩ := poisson_one_best hr he
  have e : survived rows / units rows = m₀ := by
    rw [← h3 _ hq]
    have h4 := (total_deriv poisson_climber hr (log (survived rows / units rows))).comp _ (hasDerivAt_log hq.ne')
    rw [poisson_slope_seen hr hs, exp_log hq, mul_div_cancel₀ _ hu.ne', sub_self, zero_mul] at h4
    refine (h4.congr_of_eventuallyEq ?_).deriv
    filter_upwards [lt_mem_nhds hq] with z hz
    simp only [Function.comp, exp_log hz]
  rw [e] at hq ⊢
  exact ⟨hq, h2⟩

lemma geometric_term {p : ℝ} (h0 : 0 < p) (h1 : p < 1) {r : Row} (hb : r.b = r.s ∨ r.b = ⊤) : log (chance (geometric p) r.s r.b) = (if r.b = ⊤ then 0 else log p) + r.s * log (1 - p) := by
  have q : 0 < 1 - p := sub_pos.2 h1
  rcases hb with hb | hb
  · rw [hb, chance_coe, Finset.Icc_self, Finset.sum_singleton, geometric, log_mul h0.ne' (pow_pos q _).ne', log_pow]; simp
  · rw [hb, chance_top]
    have : ∀ s : ℕ, 1 - ∑ y ∈ Finset.range s, geometric p y = (1 - p) ^ s := by
      intro s
      induction s with
      | zero => simp
      | succ s ih => rw [Finset.sum_range_succ, ← sub_sub, ih, geometric]; ring
    rw [this, log_pow]; simp

/-- With counts seen exactly and units still running, the log-likelihood of the Geometric is `F log p + S log (1 - p)`, with `F` units failed and `S` trials survived. -/
theorem geometric_running (hr : PlainRows rows) (hs : ∀ r ∈ rows, r.b = r.s ∨ r.b = ⊤) {p : ℝ} (h0 : 0 < p) (h1 : p < 1) :
    logLik rows (geometric p) = failed rows * log p + survived rows * log (1 - p) := by
  rw [logLik_eq hr]
  have e : ∀ r ∈ rows, r.n * log (chance (geometric p) r.s r.b) = log p * (if r.b = ⊤ then 0 else r.n) + log (1 - p) * (r.n * (r.s:ℝ)) := by
    intro r m
    rw [geometric_term h0 h1 (hs r m)]
    split_ifs <;> ring
  rw [List.map_congr_left e, sum_linear]; unfold failed survived; ring

/-- With counts seen exactly and units still running, one failed and one trial survived, the best `p` of the Geometric is `F / (F + S)`. -/
theorem geometric_share (hr : PlainRows rows) (hs : ∀ r ∈ rows, r.b = r.s ∨ r.b = ⊤) (he : EndsAndStarts rows) :
    failed rows / (failed rows + survived rows) ∈ Ioo (0:ℝ) 1 ∧
      ∀ p ∈ Ioc (0:ℝ) 1, p ≠ failed rows / (failed rows + survived rows) → lik rows (geometric p) < lik rows (geometric (failed rows / (failed rows + survived rows))) := by
  obtain ⟨p₀, -, h2, h3, -⟩ := geometric_one_best hr he
  obtain ⟨⟨r1, m1, e1⟩, r2, m2, e2⟩ := he
  have hF : 0 < failed rows := by
    have := List.sum_lt_sum (l := rows) (f := fun _ => (0:ℝ)) (g := fun r => if r.b = ⊤ then 0 else r.n) (fun r m => by split_ifs <;> simp [(hr.legal r m).weight.le])
      ⟨r1, m1, by simp [e1.ne, (hr.legal r1 m1).weight]⟩
    simpa [failed] using this
  have hS : 0 < survived rows := by
    have := List.sum_lt_sum (l := rows) (f := fun _ => (0:ℝ)) (g := fun r => r.n * (r.s:ℝ)) (fun r m => mul_nonneg (hr.legal r m).weight.le (by positivity))
      ⟨r2, m2, mul_pos (hr.legal r2 m2).weight (by exact_mod_cast e2)⟩
    simpa [survived] using this
  have hp : failed rows / (failed rows + survived rows) ∈ Ioo (0:ℝ) 1 := ⟨by positivity, by rw [div_lt_one (by positivity)]; linarith⟩
  have e : failed rows / (failed rows + survived rows) = p₀ := by
    rw [← h3 _ hp]
    set p := failed rows / (failed rows + survived rows) with hpd
    have q : 0 < 1 - p := sub_pos.2 hp.2
    have h4 : HasDerivAt (fun p => failed rows * log p + survived rows * log (1 - p)) (failed rows * p⁻¹ + survived rows * (-1 / (1 - p))) p :=
      ((hasDerivAt_log hp.1.ne').const_mul _).add ((((hasDerivAt_id p).const_sub 1).log q.ne').const_mul _)
    have h5 : failed rows * p⁻¹ + survived rows * (-1 / (1 - p)) = 0 := by
      have h6 : 1 - p = survived rows / (failed rows + survived rows) := by rw [hpd]; field_simp; ring
      rw [h6, hpd]; field_simp; ring
    rw [h5] at h4
    refine (h4.congr_of_eventuallyEq ?_).deriv
    filter_upwards [isOpen_Ioo.mem_nhds hp] with z hz
    exact geometric_running hr hs hz.1 hz.2
  rw [e] at hp ⊢
  exact ⟨hp, h2⟩

end Surpyval.CountsPoissonGeometric

#print axioms Surpyval.CountsPoissonGeometric.poisson_all_zero
#print axioms Surpyval.CountsPoissonGeometric.poisson_none
#print axioms Surpyval.CountsPoissonGeometric.poisson_one_best
#print axioms Surpyval.CountsPoissonGeometric.geometric_all_zero
#print axioms Surpyval.CountsPoissonGeometric.geometric_none
#print axioms Surpyval.CountsPoissonGeometric.geometric_one_best
#print axioms Surpyval.CountsPoissonGeometric.poisson_mean
#print axioms Surpyval.CountsPoissonGeometric.geometric_share
