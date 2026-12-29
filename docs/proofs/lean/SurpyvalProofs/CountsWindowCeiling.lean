import SurpyvalProofs.CountsConvexLogs

/-!
# The NegativeBinomial in windows: a ceiling over a box

Theorems 18 to 20 of `docs/proofs/counts.rst`. A member has `a = r q` and `q = 1 - p`; `u = log a` and `v = log q`. A box is given by the ends of `a` and `q`, so that an edge (`u = -∞` or `v = -∞`) is the end 0.
-/

open Real Set Filter Topology

namespace Surpyval.CountsWindowCeiling

open CountsDefinitions CountsLaws CountsMembers CountsWindows CountsWindowNegBin CountsConvexLogs

variable {rows : List Row}

/-- `C`: the logs of the sums over what the rows say. -/
noncomputable def partC (rows : List Row) (a q : ℝ) : ℝ := (rows.map fun r => r.n * log (mass a q r.e r.s r.b)).sum

/-- `W`: the logs of the sums over the windows. -/
noncomputable def partW (rows : List Row) (a q : ℝ) : ℝ := (rows.map fun r => r.n * log (mass a q r.e r.e r.d)).sum

/-- The log-likelihood at the page's `a` and `q`. -/
noncomputable def logAt (rows : List Row) (a q : ℝ) : ℝ := (rows.map fun r => r.n * log (winShare a q r)).sum

/-- It is that of the member. -/
lemma logAt_eq (hr : ∀ r ∈ rows, r.Legal) {x : ℝ × ℝ} (hx : x ∈ NegSet) : logLik rows (negBin x.1 x.2) = logAt rows (x.1 * (1 - x.2)) (1 - x.2) := by
  unfold logLik logAt
  rw [List.map_congr_left fun r m => by rw [member_share (negBin_law hx.1 hx.2.1 hx.2.2) (hr r m)]]

/-! ## The sums rise -/

lemma mass_pos {a q : ℝ} (ha : 0 < a) (hq : 0 ≤ q) {e s : ℕ} (hes : e ≤ s) {b : ℕ∞} (hsb : (s : ℕ∞) ≤ b) (hc : q < 1 ∨ b ≠ ⊤) : 0 < mass a q e s b := by
  induction b using ENat.recTopCoe with
  | top =>
    have := (tail_summable ha.le hq (hc.resolve_right (by simp)) hes).le_tsum 0 fun y _ => wm_nonneg ha.le hq _ _
    rw [mass_top]; exact (wm_pos ha hq e _).trans_le this
  | coe b =>
    have hsb : s ≤ b := by exact_mod_cast hsb
    rw [mass_coe]; exact Finset.sum_pos (fun y _ => wm_pos ha hq e y) ⟨s, Finset.left_mem_Icc.mpr hsb⟩

lemma mass_mono {a a' q q' : ℝ} (ha : 0 ≤ a) (hq : 0 ≤ q) (h1 : a ≤ a') (h2 : q ≤ q') {e s : ℕ} (hes : e ≤ s) {b : ℕ∞} (hc : q' < 1 ∨ b ≠ ⊤) : mass a q e s b ≤ mass a' q' e s b := by
  induction b using ENat.recTopCoe with
  | top =>
    have hq1 := hc.resolve_right (by simp)
    exact (tail_summable ha hq (h2.trans_lt hq1) hes).tsum_le_tsum (fun y => wm_mono ha hq h1 h2 e _) (tail_summable (ha.trans h1) (hq.trans h2) hq1 hes)
  | coe b => rw [mass_coe, mass_coe]; exact Finset.sum_le_sum fun y _ => wm_mono ha hq h1 h2 e y

lemma window_order {r : Row} (hr : r.Legal) : (r.e : ℕ∞) ≤ r.d := ((Nat.cast_le.mpr hr.start).trans hr.order).trans hr.stop

lemma partC_mono (hr : ∀ r ∈ rows, r.Legal) {a a' q q' : ℝ} (ha : 0 < a) (hq : 0 ≤ q) (h1 : a ≤ a') (h2 : q ≤ q') (hc : q' < 1 ∨ ∀ r ∈ rows, r.b ≠ ⊤) : partC rows a q ≤ partC rows a' q' :=
  List.sum_le_sum fun r m => mul_le_mul_of_nonneg_left (log_le_log (mass_pos ha hq (hr r m).start (hr r m).order (hc.imp h2.trans_lt fun h => h r m)) (mass_mono ha.le hq h1 h2 (hr r m).start (hc.imp id fun h => h r m))) (hr r m).weight.le

lemma partW_mono (hr : ∀ r ∈ rows, r.Legal) {a a' q q' : ℝ} (ha : 0 ≤ a) (hq : 0 ≤ q) (h1 : a ≤ a') (h2 : q ≤ q') (hq1 : q' < 1) : partW rows a q ≤ partW rows a' q' :=
  List.sum_le_sum fun r m => mul_le_mul_of_nonneg_left (log_le_log (zero_lt_one.trans_le (one_le_mass ha hq (h2.trans_lt hq1) (window_order (hr r m)))) (mass_mono ha hq h1 h2 le_rfl (Or.inl hq1))) (hr r m).weight.le

lemma logAt_split (hr : ∀ r ∈ rows, r.Legal) {a q : ℝ} (ha : 0 < a) (hq : 0 ≤ q) (hq1 : q < 1) : logAt rows a q = partC rows a q - partW rows a q := by
  unfold logAt partC partW
  have : ∀ r ∈ rows, r.n * log (winShare a q r) = r.n * log (mass a q r.e r.s r.b) - r.n * log (mass a q r.e r.e r.d) := fun r m => by
    unfold winShare
    rw [log_div (mass_pos ha hq (hr r m).start (hr r m).order (Or.inl hq1)).ne' (mass_pos ha hq le_rfl (window_order (hr r m)) (Or.inl hq1)).ne']; ring
  rw [List.map_congr_left this]
  clear hr this
  induction rows with
  | nil => simp
  | cons r rows ih => simp only [List.map_cons, List.sum_cons, ih]; ring

/-! ## Theorem 18 -/

/-- Where the logs of `a` and `q` may be: `v < 0`, or anywhere where every range has an end. -/
def logSpace : Set (ℝ × ℝ) := {x | x.2 < 0}

lemma logSpace_convex : Convex ℝ logSpace := fun x hx y hy s t hs ht hst => by
  have h1 : x.2 < 0 := hx
  have h2 : y.2 < 0 := hy
  change s * x.2 + t * y.2 < 0
  rcases hs.eq_or_lt with rfl | hs
  · rw [zero_add] at hst; subst hst; linarith
  · nlinarith [mul_neg_of_pos_of_neg hs h1, mul_nonpos_of_nonneg_of_nonpos ht h2.le]

lemma wm_logConv {K : Set (ℝ × ℝ)} (hK : Convex ℝ K) (e y : ℕ) : LogConv K fun x => wm (exp x.1) (exp x.2) e y := by
  unfold wm
  refine logConv_prod hK fun j _ => ?_
  have h1 : LogConv K fun x => exp x.1 := logConv_exp hK (LinearMap.fst ℝ ℝ ℝ)
  have h2 : LogConv K fun x => exp x.2 := logConv_exp hK (LinearMap.snd ℝ ℝ ℝ)
  have := (h1.add (h2.mul (logConv_const hK (Nat.cast_nonneg j)))).mul (logConv_const hK (c := 1 / ((j : ℝ) + 1)) (by positivity))
  simpa only [mul_one_div] using this

lemma mass_logConv {K : Set (ℝ × ℝ)} (hK : Convex ℝ K) {e s : ℕ} (hes : e ≤ s) {b : ℕ∞} (hc : K ⊆ logSpace ∨ b ≠ ⊤) : LogConv K fun x => mass (exp x.1) (exp x.2) e s b := by
  induction b using ENat.recTopCoe with
  | top =>
    have h := hc.resolve_right (by simp)
    exact logConv_tsum hK (fun y => wm_logConv hK e (s + y)) fun x hx => tail_summable (exp_pos _).le (exp_pos _).le (exp_lt_one_iff.mpr (h hx)) hes
  | coe b => exact logConv_sum hK fun y _ => wm_logConv hK e y

lemma sum_convex {K : Set (ℝ × ℝ)} (hK : Convex ℝ K) {f : Row → ℝ × ℝ → ℝ} (hr : ∀ r ∈ rows, r.Legal) (h : ∀ r ∈ rows, ConvexOn ℝ K (f r)) : ConvexOn ℝ K fun x => (rows.map fun r => r.n * f r x).sum := by
  induction rows with
  | nil => simpa using convexOn_const 0 hK
  | cons r rows ih =>
    simp only [List.map_cons, List.sum_cons]
    exact ((h r List.mem_cons_self).smul (hr r List.mem_cons_self).weight.le).add (ih (fun q hq => hr q (List.mem_cons_of_mem _ hq)) fun q hq => h q (List.mem_cons_of_mem _ hq))

lemma partC_convex {K : Set (ℝ × ℝ)} (hK : Convex ℝ K) (hr : ∀ r ∈ rows, r.Legal) (hc : K ⊆ logSpace ∨ ∀ r ∈ rows, r.b ≠ ⊤) : ConvexOn ℝ K fun x => partC rows (exp x.1) (exp x.2) :=
  sum_convex hK hr fun r m => (mass_logConv hK (hr r m).start (hc.imp id fun h => h r m)).log fun _ hx => mass_pos (exp_pos _) (exp_pos _).le (hr r m).start (hr r m).order (hc.imp (fun h => exp_lt_one_iff.mpr (h hx)) fun h => h r m)

lemma partW_convex {K : Set (ℝ × ℝ)} (hK : Convex ℝ K) (hr : ∀ r ∈ rows, r.Legal) (hc : K ⊆ logSpace ∨ ∀ r ∈ rows, r.d ≠ ⊤) : ConvexOn ℝ K fun x => partW rows (exp x.1) (exp x.2) :=
  sum_convex hK hr fun r m => (mass_logConv hK le_rfl (hc.imp id fun h => h r m)).log fun _ hx => mass_pos (exp_pos _) (exp_pos _).le le_rfl (window_order (hr r m)) (hc.imp (fun h => exp_lt_one_iff.mpr (h hx)) fun h => h r m)

/-- **Theorem 18** of counts.rst. At `u = log a` and `v = log q < 0` the log-likelihood is `C - W`, both convex in `(u, v)` together, and neither falls in `u` or in `v`. -/
theorem negBin_window_two_convex (hr : ∀ r ∈ rows, r.Legal) :
    (∀ x ∈ logSpace, logAt rows (exp x.1) (exp x.2) = partC rows (exp x.1) (exp x.2) - partW rows (exp x.1) (exp x.2)) ∧
      ConvexOn ℝ logSpace (fun x => partC rows (exp x.1) (exp x.2)) ∧ ConvexOn ℝ logSpace (fun x => partW rows (exp x.1) (exp x.2)) ∧
      MonotoneOn (fun x : ℝ × ℝ => partC rows (exp x.1) (exp x.2)) logSpace ∧ MonotoneOn (fun x : ℝ × ℝ => partW rows (exp x.1) (exp x.2)) logSpace := by
  have q1 : ∀ x ∈ logSpace, exp x.2 < 1 := fun x hx => exp_lt_one_iff.mpr hx
  exact ⟨fun x hx => logAt_split hr (exp_pos _) (exp_pos _).le (q1 x hx), partC_convex logSpace_convex hr (Or.inl Subset.rfl), partW_convex logSpace_convex hr (Or.inl Subset.rfl),
    fun x _ y hy h => partC_mono hr (exp_pos _) (exp_pos _).le (exp_le_exp.mpr h.1) (exp_le_exp.mpr h.2) (Or.inl (q1 y hy)), fun x _ y hy h => partW_mono hr (exp_pos _).le (exp_pos _).le (exp_le_exp.mpr h.1) (exp_le_exp.mpr h.2) (q1 y hy)⟩

/-- **Theorem 18** of counts.rst, where every window ends: `v = 0`, and even `v > 0`, are no exception. -/
theorem negBin_shut_two_convex (hr : ∀ r ∈ rows, r.Legal) (hd : ∀ r ∈ rows, r.d ≠ ⊤) :
    (∀ x : ℝ × ℝ, logAt rows (exp x.1) (exp x.2) = partC rows (exp x.1) (exp x.2) - partW rows (exp x.1) (exp x.2)) ∧
      ConvexOn ℝ univ (fun x : ℝ × ℝ => partC rows (exp x.1) (exp x.2)) ∧ ConvexOn ℝ univ (fun x : ℝ × ℝ => partW rows (exp x.1) (exp x.2)) ∧
      Monotone (fun x : ℝ × ℝ => partC rows (exp x.1) (exp x.2)) ∧ Monotone (fun x : ℝ × ℝ => partW rows (exp x.1) (exp x.2)) := by
  have hb : ∀ r ∈ rows, r.b ≠ ⊤ := fun r m => ne_top_of_le_ne_top (hd r m) (hr r m).stop
  refine ⟨fun x => ?_, partC_convex convex_univ hr (Or.inr hb), partW_convex convex_univ hr (Or.inr hd), fun x y h => partC_mono hr (exp_pos _) (exp_pos _).le (exp_le_exp.mpr h.1) (exp_le_exp.mpr h.2) (Or.inr hb), fun x y h => ?_⟩
  · unfold logAt partC partW
    have : ∀ r ∈ rows, r.n * log (winShare (exp x.1) (exp x.2) r) = r.n * log (mass (exp x.1) (exp x.2) r.e r.s r.b) - r.n * log (mass (exp x.1) (exp x.2) r.e r.e r.d) := fun r m => by
      unfold winShare
      rw [log_div (mass_pos (exp_pos _) (exp_pos _).le (hr r m).start (hr r m).order (Or.inr (hb r m))).ne' (mass_pos (exp_pos _) (exp_pos _).le le_rfl (window_order (hr r m)) (Or.inr (hd r m))).ne']; ring
    rw [List.map_congr_left this]
    clear hr hd hb this
    induction rows with
    | nil => simp
    | cons r rows ih => simp only [List.map_cons, List.sum_cons, ih]; ring
  · exact List.sum_le_sum fun r m => mul_le_mul_of_nonneg_left (log_le_log (mass_pos (exp_pos _) (exp_pos _).le le_rfl (window_order (hr r m)) (Or.inr (hd r m))) (mass_mono (exp_pos _).le (exp_pos _).le (exp_le_exp.mpr h.1) (exp_le_exp.mpr h.2) le_rfl (Or.inr (hd r m)))) (hr r m).weight.le

/-! ## Theorem 19 -/

/-- Every row adds at most 0, so rows can be left out of a ceiling. -/
lemma logAt_le_some (hr : ∀ r ∈ rows, r.Legal) {a q : ℝ} (ha : 0 < a) (hq : 0 < q) (hq1 : q < 1) (P : Row → Bool) : logAt rows a q ≤ logAt (rows.filter P) a q := by
  unfold logAt
  induction rows with
  | nil => simp
  | cons r rows ih =>
    have ih := ih fun s hs => hr s (List.mem_cons_of_mem _ hs)
    have hl := hr r List.mem_cons_self
    obtain ⟨h1, h2, h3⟩ := memberOf_mem ha hq hq1
    have L := negBin_law h1 h2 h3
    have neg : r.n * log (winShare a q r) ≤ 0 := by
      rw [← memberOf_share ha hq hq1 hl]
      exact mul_nonpos_of_nonneg_of_nonpos hl.weight.le (log_nonpos (L.share_pos hl).le (share_lt_one L hl).le)
    rw [List.filter_cons]
    split_ifs with h
    · simp only [List.map_cons, List.sum_cons]; linarith
    · simp only [List.map_cons, List.sum_cons]; linarith

/-- **Theorem 19 (a)** of counts.rst. On the box `a₀ ≤ a ≤ a₁`, `q₀ ≤ q ≤ q₁` the log-likelihood is at most the highest value of `C - Λ` at its corners, for any plane `Λ` in `(log a, log q)` that is nowhere above `W` there. (Where `q₁ = 1` every row has to end, or `C` has no value there: the others are left out.) -/
theorem negBin_window_ceiling_plane (hr : ∀ r ∈ rows, r.Legal) {a0 a1 q0 q1 : ℝ} (ha0 : 0 < a0) (hq0 : 0 < q0) (hq1 : q1 < 1 ∨ q1 = 1 ∧ ∀ r ∈ rows, r.b ≠ ⊤) {c cu cv M : ℝ}
    (hW : ∀ a ∈ Icc a0 a1, ∀ q ∈ Icc q0 q1, q < 1 → c + cu * log a + cv * log q ≤ partW rows a q)
    (hM : ∀ a ∈ ({a0, a1} : Set ℝ), ∀ q ∈ ({q0, q1} : Set ℝ), partC rows a q - (c + cu * log a + cv * log q) ≤ M) {a q : ℝ} (ha : a ∈ Icc a0 a1) (hq : q ∈ Icc q0 q1) (hq' : q < 1) : logAt rows a q ≤ M := by
  have a0' := ha0.trans_le ha.1
  have q0' := hq0.trans_le hq.1
  have a1' := ha0.trans_le (ha.1.trans ha.2)
  have q1' := hq0.trans_le (hq.1.trans hq.2)
  rw [logAt_split hr a0' q0'.le hq']
  refine (sub_le_sub_left (hW a ha q hq hq') _).trans ?_
  have hsub : (Icc (log a0) (log a1) ×ˢ Icc (log q0) (log q1) ⊆ logSpace) ∨ ∀ r ∈ rows, r.b ≠ ⊤ := hq1.imp (fun h x hx => hx.2.2.trans_lt (log_neg q1' h)) fun h => h.2
  have cv1 : ConvexOn ℝ (Icc (log a0) (log a1) ×ˢ Icc (log q0) (log q1)) fun x => partC rows (exp x.1) (exp x.2) - (c + cu * x.1 + cv * x.2) := by
    have K : Convex ℝ (Icc (log a0) (log a1) ×ˢ Icc (log q0) (log q1)) := (convex_Icc _ _).prod (convex_Icc _ _)
    refine (partC_convex K hr hsub).sub ⟨K, fun x _ y _ s t _ _ hst => le_of_eq ?_⟩
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
    linear_combination c * hst
  have := corner_highest cv1 (M := M) ?_ ?_ ?_ ?_ (x := (log a, log q)) ⟨⟨log_le_log ha0 ha.1, log_le_log a0' ha.2⟩, log_le_log hq0 hq.1, log_le_log q0' hq.2⟩
  · simpa only [exp_log a0', exp_log q0'] using this
  all_goals simp only [exp_log ha0, exp_log hq0, exp_log a1', exp_log q1']
  · exact hM a0 (by simp) q0 (by simp)
  · exact hM a0 (by simp) q1 (by simp)
  · exact hM a1 (by simp) q0 (by simp)
  · exact hM a1 (by simp) q1 (by simp)

/-- **Theorem 19 (a)** of counts.rst for a box on the edge `u = -∞`: the plane is level across that side and nowhere above `W` on the edge itself, and the corners are those of the far side. -/
theorem negBin_window_ceiling_edge_a (hr : ∀ r ∈ rows, r.Legal) {a1 q0 q1 : ℝ} (hq0 : 0 < q0) (hq1 : q1 < 1 ∨ q1 = 1 ∧ ∀ r ∈ rows, r.b ≠ ⊤) {c cv M : ℝ}
    (hW : ∀ q ∈ Icc q0 q1, q < 1 → c + cv * log q ≤ partW rows 0 q) (hM : ∀ q ∈ ({q0, q1} : Set ℝ), partC rows a1 q - (c + cv * log q) ≤ M) {a q : ℝ} (ha : a ∈ Ioc 0 a1) (hq : q ∈ Icc q0 q1) (hq' : q < 1) : logAt rows a q ≤ M := by
  have a1' := ha.1.trans_le ha.2
  have q0' := hq0.trans_le hq.1
  have h1 := partW_mono hr le_rfl q0'.le ha.1.le le_rfl hq'
  have h2 := partC_mono hr ha.1 q0'.le ha.2 le_rfl (Or.inl hq')
  rw [logAt_split hr ha.1 q0'.le hq']
  -- on the far side
  have q1' := hq0.trans_le (hq.1.trans hq.2)
  have hsub : (Icc (log a1) (log a1) ×ˢ Icc (log q0) (log q1) ⊆ logSpace) ∨ ∀ r ∈ rows, r.b ≠ ⊤ := hq1.imp (fun h x hx => hx.2.2.trans_lt (log_neg q1' h)) fun h => h.2
  have cv1 : ConvexOn ℝ (Icc (log a1) (log a1) ×ˢ Icc (log q0) (log q1)) fun x => partC rows (exp x.1) (exp x.2) - (c + 0 * x.1 + cv * x.2) := by
    have K : Convex ℝ (Icc (log a1) (log a1) ×ˢ Icc (log q0) (log q1)) := (convex_Icc _ _).prod (convex_Icc _ _)
    refine (partC_convex K hr hsub).sub ⟨K, fun x _ y _ s t _ _ hst => le_of_eq ?_⟩
    simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul, zero_mul, add_zero]
    linear_combination c * hst
  have h3 := hM q0 (by simp)
  have h4 := hM q1 (by simp)
  have := corner_highest cv1 (M := M) (by simpa only [exp_log a1', exp_log hq0, zero_mul, add_zero] using h3) (by simpa only [exp_log a1', exp_log q1', zero_mul, add_zero] using h4) (by simpa only [exp_log a1', exp_log hq0, zero_mul, add_zero] using h3) (by simpa only [exp_log a1', exp_log q1', zero_mul, add_zero] using h4) (x := (log a1, log q)) ⟨⟨le_rfl, le_rfl⟩, log_le_log hq0 hq.1, log_le_log q0' hq.2⟩
  simp only [exp_log a1', exp_log q0', zero_mul, add_zero] at this
  linarith [hW q hq hq']

/-- **Theorem 19 (a)** of counts.rst for a box on the edge `v = -∞`. -/
theorem negBin_window_ceiling_edge_q (hr : ∀ r ∈ rows, r.Legal) {a0 a1 q1 : ℝ} (ha0 : 0 < a0) (hq1 : q1 < 1 ∨ q1 = 1 ∧ ∀ r ∈ rows, r.b ≠ ⊤) {c cu M : ℝ}
    (hW : ∀ a ∈ Icc a0 a1, c + cu * log a ≤ partW rows a 0) (hM : ∀ a ∈ ({a0, a1} : Set ℝ), partC rows a q1 - (c + cu * log a) ≤ M) {a q : ℝ} (ha : a ∈ Icc a0 a1) (hq : q ∈ Ioc 0 q1) (hq' : q < 1) : logAt rows a q ≤ M := by
  have a0' := ha0.trans_le ha.1
  have a1' := ha0.trans_le (ha.1.trans ha.2)
  have q1' := hq.1.trans_le hq.2
  have h1 := partW_mono hr a0'.le le_rfl le_rfl hq.1.le hq'
  have h2 := partC_mono hr a0' hq.1.le le_rfl hq.2 (hq1.imp id fun h => h.2)
  rw [logAt_split hr a0' hq.1.le hq']
  have hsub : (Icc (log a0) (log a1) ×ˢ Icc (log q1) (log q1) ⊆ logSpace) ∨ ∀ r ∈ rows, r.b ≠ ⊤ := hq1.imp (fun h x hx => hx.2.2.trans_lt (log_neg q1' h)) fun h => h.2
  have cv1 : ConvexOn ℝ (Icc (log a0) (log a1) ×ˢ Icc (log q1) (log q1)) fun x => partC rows (exp x.1) (exp x.2) - (c + cu * x.1 + 0 * x.2) := by
    have K : Convex ℝ (Icc (log a0) (log a1) ×ˢ Icc (log q1) (log q1)) := (convex_Icc _ _).prod (convex_Icc _ _)
    refine (partC_convex K hr hsub).sub ⟨K, fun x _ y _ s t _ _ hst => le_of_eq ?_⟩
    simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul, zero_mul, add_zero]
    linear_combination c * hst
  have h3 := hM a0 (by simp)
  have h4 := hM a1 (by simp)
  have := corner_highest cv1 (M := M) (by simpa only [exp_log q1', exp_log ha0, zero_mul, add_zero] using h3) (by simpa only [exp_log q1', exp_log ha0, zero_mul, add_zero] using h3) (by simpa only [exp_log a1', exp_log q1', zero_mul, add_zero] using h4) (by simpa only [exp_log a1', exp_log q1', zero_mul, add_zero] using h4) (x := (log a, log q1)) ⟨⟨log_le_log ha0 ha.1, log_le_log a0' ha.2⟩, le_rfl, le_rfl⟩
  simp only [exp_log a0', exp_log q1', zero_mul, add_zero] at this
  linarith [hW a ha]

/-- **Theorem 19 (b)** of counts.rst: at most `C` at the far corner less `W` at the near one, which can be on an edge or on both. For some of the rows alone it holds with `logAt_le_some`. -/
theorem negBin_window_ceiling_ends (hr : ∀ r ∈ rows, r.Legal) {a0 a1 q0 q1 : ℝ} (ha0 : 0 ≤ a0) (hq0 : 0 ≤ q0) (hq1 : q1 < 1 ∨ ∀ r ∈ rows, r.b ≠ ⊤) {a q : ℝ} (ha : 0 < a) (hq : 0 < q) (hq' : q < 1) (h1 : a ∈ Icc a0 a1) (h2 : q ∈ Icc q0 q1) :
    logAt rows a q ≤ partC rows a1 q1 - partW rows a0 q0 := by
  rw [logAt_split hr ha hq.le hq']
  linarith [partC_mono hr ha hq.le h1.2 h2.2 hq1, partW_mono hr ha0 hq0 h1.1 h2.1 hq']

/-- With larger `a` and `q` a unit's chance to have a count of `b` or less in its window is not higher. -/
lemma low_share {a a' q q' : ℝ} (ha : 0 ≤ a) (hq : 0 ≤ q) (h1 : a ≤ a') (h2 : q ≤ q') (hq1 : q' < 1) {e b : ℕ} (heb : e ≤ b) {d : ℕ∞} (hd : (b : ℕ∞) ≤ d) : mass a' q' e e (b : ℕ∞) / mass a' q' e e d ≤ mass a q e e (b : ℕ∞) / mass a q e e d := by
  have ha' := ha.trans h1
  have hq' := hq.trans h2
  have hed : (e : ℕ∞) ≤ d := (Nat.cast_le.mpr heb).trans hd
  have p1 := zero_lt_one.trans_le (one_le_mass (e := e) ha hq (h2.trans_lt hq1) hed)
  have p2 := zero_lt_one.trans_le (one_le_mass (e := e) ha' hq' hq1 hed)
  -- one count of at most `b`, one of more
  have cross : ∀ x y, e ≤ x → x ≤ y → wm a' q' e x * wm a q e y ≤ wm a q e x * wm a' q' e y := fun x y hx hxy => by
    have s1 : ∀ a q : ℝ, wm a q e y = wm a q e x * wm a q x y := fun a q => (Finset.prod_Ico_consecutive _ hx hxy).symm
    rw [s1 a q, s1 a' q']
    have := wm_mono ha hq h1 h2 x y
    have n1 := wm_nonneg ha hq e x
    have n2 := wm_nonneg ha' hq' e x
    nlinarith [mul_nonneg n1 n2]
  rw [div_le_div_iff₀ p2 p1]
  induction d using ENat.recTopCoe with
  | top =>
    have split : ∀ a q : ℝ, 0 ≤ a → 0 ≤ q → q < 1 → mass a q e e ⊤ = mass a q e e (b : ℕ∞) + mass a q e (b + 1) ⊤ := fun a q h1 h2 h3 => by
      have h := (tail_summable h1 h2 h3 (le_refl e)).sum_add_tsum_nat_add (b + 1 - e)
      rw [mass_top, mass_top, mass_coe, ← h]
      congr 1
      · rw [← Finset.sum_Ico_eq_sum_range]; exact Finset.sum_congr (by ext y; simp only [Finset.mem_Ico, Finset.mem_Icc]; omega) fun _ _ => rfl
      · exact tsum_congr fun y => by congr 1; omega
    rw [split a q ha hq (h2.trans_lt hq1), split a' q' ha' hq' hq1, mul_add, mul_add]
    have s1 := tail_summable (e := e) (s := b + 1) ha hq (h2.trans_lt hq1) (by omega)
    have s2 := tail_summable (e := e) (s := b + 1) ha' hq' hq1 (by omega)
    have : mass a' q' e e (b : ℕ∞) * mass a q e (b + 1) ⊤ ≤ mass a q e e (b : ℕ∞) * mass a' q' e (b + 1) ⊤ := by
      rw [mass_coe, mass_coe, mass_top, mass_top, Finset.sum_mul, Finset.sum_mul]
      refine Finset.sum_le_sum fun x hx => ?_
      rw [← tsum_mul_left, ← tsum_mul_left]
      obtain ⟨x1, x2⟩ := Finset.mem_Icc.mp hx
      exact (s1.mul_left _).tsum_le_tsum (fun y => cross x _ x1 (by omega)) (s2.mul_left _)
    linarith [mul_comm (mass a' q' e e (b : ℕ∞)) (mass a q e e (b : ℕ∞))]
  | coe d =>
    have hd : b ≤ d := by exact_mod_cast hd
    have split : ∀ a q : ℝ, mass a q e e (d : ℕ∞) = mass a q e e (b : ℕ∞) + ∑ y ∈ Finset.Ioc b d, wm a q e y := fun a q => by
      rw [mass_coe, mass_coe, ← Finset.sum_union (Finset.disjoint_left.mpr fun y h1 h2 => by have := (Finset.mem_Icc.mp h1).2; have := (Finset.mem_Ioc.mp h2).1; omega)]
      exact Finset.sum_congr (by ext y; simp only [Finset.mem_Ioc, Finset.mem_Icc, Finset.mem_union]; omega) fun _ _ => rfl
    rw [split a q, split a' q', mul_add, mul_add]
    have : mass a' q' e e (b : ℕ∞) * ∑ y ∈ Finset.Ioc b d, wm a q e y ≤ mass a q e e (b : ℕ∞) * ∑ y ∈ Finset.Ioc b d, wm a' q' e y := by
      rw [mass_coe, mass_coe, Finset.sum_mul, Finset.sum_mul]
      refine Finset.sum_le_sum fun x hx => ?_
      rw [Finset.mul_sum, Finset.mul_sum]
      obtain ⟨x1, x2⟩ := Finset.mem_Icc.mp hx
      exact Finset.sum_le_sum fun y hy => cross x y x1 (by have := (Finset.mem_Ioc.mp hy).1; omega)
    linarith [mul_comm (mass a' q' e e (b : ℕ∞)) (mass a q e e (b : ℕ∞))]

open Classical in
/-- **Theorem 19 (c)** of counts.rst: at most the sum, over the rows that end, of `n log P(y ≤ b)` at the near corner. The box can reach to `a = ∞` and to `q = 1`. -/
theorem negBin_window_ceiling_low (hr : ∀ r ∈ rows, r.Legal) {a0 q0 : ℝ} (ha0 : 0 ≤ a0) (hq0 : 0 ≤ q0) {a q : ℝ} (ha : 0 < a) (hq : 0 < q) (hq' : q < 1) (h1 : a0 ≤ a) (h2 : q0 ≤ q) :
    logAt rows a q ≤ ((rows.filter fun r => r.Ends).map fun r => r.n * log (mass a0 q0 r.e r.e r.b / mass a0 q0 r.e r.e r.d)).sum := by
  refine (logAt_le_some hr ha hq hq' _).trans (List.sum_le_sum fun r m => ?_)
  obtain ⟨m, he⟩ := List.mem_filter.mp m
  have he : r.Ends := by simpa using he
  have hl := hr r m
  refine mul_le_mul_of_nonneg_left ?_ hl.weight.le
  obtain ⟨b, hb⟩ : ∃ b : ℕ, r.b = b := ⟨_, (ENat.natCast_toNat (ne_of_lt he)).symm⟩
  have hsb : r.s ≤ b := by have := hl.order; rw [hb] at this; exact_mod_cast this
  have hbd : (b : ℕ∞) ≤ r.d := by rw [← hb]; exact hl.stop
  have w := mass_pos ha hq.le (le_refl r.e) (window_order hl) (Or.inl hq')
  refine log_le_log (div_pos (mass_pos ha hq.le hl.start hl.order (Or.inl hq')) w) ?_
  rw [hb]
  refine le_trans ?_ (low_share ha0 hq0 h1 h2 hq' (hl.start.trans hsb) hbd)
  refine div_le_div_of_nonneg_right ?_ w.le
  rw [hb, mass_coe, mass_coe]
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.Icc_subset_Icc hl.start le_rfl) fun y _ _ => wm_nonneg ha.le hq.le _ _

end Surpyval.CountsWindowCeiling

#print axioms Surpyval.CountsWindowCeiling.negBin_window_two_convex
#print axioms Surpyval.CountsWindowCeiling.negBin_shut_two_convex
#print axioms Surpyval.CountsWindowCeiling.negBin_window_ceiling_plane
#print axioms Surpyval.CountsWindowCeiling.negBin_window_ceiling_edge_a
#print axioms Surpyval.CountsWindowCeiling.negBin_window_ceiling_edge_q
#print axioms Surpyval.CountsWindowCeiling.negBin_window_ceiling_ends
#print axioms Surpyval.CountsWindowCeiling.negBin_window_ceiling_low
