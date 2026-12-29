import SurpyvalProofs.OffsetsMixturesManyPeaks

/-!
# How many peaks an offset can give: the theorems

Theorems 6, 7 and 7a of `docs/proofs/offsets_mixtures.rst`, in the package's own parameters and with whole counts.

The proof is not the page's word for word: the page takes uniform limits and (B), here a zigzag of the best log-likelihood at
finitely many offsets is kept while failures are added one age at a time. Theorem 6 comes from the data of Theorem 7a, to which
one running unit at each of `K` ages before the first failure is added when all other counts are large.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesPeakCount

open OffsetsMixturesNoBest OffsetsMixturesOffsetRows OffsetsMixturesProfile OffsetsMixturesStable OffsetsMixturesZigzag
open OffsetsMixturesManyPeaks FirstPageRows OffsetsMixturesLaws
open OffsetsMixturesLogNormal (N lognormal_total offset_one_best total_concave Explains)
open OffsetsMixturesHeld (stdLaw stdLaw_φ)
open Surpyval.LS (seenChance)

variable {L : FirstPageLaw.Law} {ι : Type} [Fintype ι]

/-! ## Other weights -/

/-- Rows named by `ι`: what is known of row `i` and its weight. -/
noncomputable def rowsOf (seen : ι → Seen) (w : ι → ℝ) : List OffRow := (Finset.univ : Finset ι).toList.map fun i => ⟨seen i, w i⟩

lemma total_rowsOf (seen : ι → Seen) (w : ι → ℝ) (γ : ℝ) (q : ℝ × ℝ) :
    total L (rowsOf seen w) γ q = ∑ i, w i * rowVal L ⟨seen i, 1⟩ γ q := by
  rw [total, rowsOf, List.map_map, ← Finset.sum_map_toList]
  congr 1
  refine List.map_congr_left fun i _ => ?_
  simp only [Function.comp, rowVal, one_mul]

/-- At one offset, the weights `w` have the best `(a, b)` `q₀` and the value `v`. -/
def Held (L : FirstPageLaw.Law) (seen : ι → Seen) (w : ι → ℝ) (γ v : ℝ) : Prop :=
  ∃ q₀ ∈ half, (∀ q ∈ half, q ≠ q₀ → total L (rowsOf seen w) γ q < total L (rowsOf seen w) γ q₀) ∧ total L (rowsOf seen w) γ q₀ = v

/-- The value at the best of weights near `w` is near the one of `w`. -/
lemma held_near {seen : ι → Seen} {w : ι → ℝ} {x₁ γ v c c' : ℝ} (hγ : γ < x₁) (hfit : ∀ i, (⟨seen i, 1⟩ : OffRow).Fits x₁)
    (h : Held L seen w γ v) (hc : c < v) (hc' : v < c') :
    ∀ᶠ w' in 𝓝 w, (∀ i, 0 < w' i) → ∀ v', Held L seen w' γ v' → c < v' ∧ v' < c' := by
  obtain ⟨q₀, hq₀, htop, rfl⟩ := h
  have hrow (i : ι) : ∀ q ∈ half, ContinuousAt (rowVal L ⟨seen i, 1⟩ γ) q := fun q hq =>
    ContinuousAt.comp (g := fun z : ℝ × (ℝ × ℝ) => rowVal L ⟨seen i, 1⟩ z.1 z.2) (f := fun q => (γ, q))
      ((rowVal_continuous L (hfit i)).continuousAt ((isOpen_Iio.prod isOpen_half).mem_nhds ⟨hγ, hq⟩)) (by fun_prop)
  have hlim : ∀ q ∈ half, Tendsto (fun z : (ι → ℝ) × (ℝ × ℝ) => total L (rowsOf seen z.1) γ z.2) (𝓝 w ×ˢ 𝓝 q)
      (𝓝 (total L (rowsOf seen w) γ q)) := by
    intro q hq
    simp only [total_rowsOf]
    refine tendsto_finsetSum _ fun i _ => Tendsto.mul ?_ ((hrow i q hq).tendsto.comp tendsto_snd)
    exact ((continuous_apply i).tendsto w).comp tendsto_fst
  -- the weights can be any, so take the concave ones: below 0 they are put to 0
  have hF : ∀ᶠ w' in 𝓝 w ⊓ 𝓟 {w' | ∀ i, 0 < w' i}, ConcaveOn ℝ half (total L (rowsOf seen w') γ) := by
    filter_upwards [mem_inf_of_right (mem_principal_self _)] with w' hw'
    have hr : ∀ r ∈ rowsOf seen w', r.Fits x₁ := by
      intro r hr
      obtain ⟨i, -, rfl⟩ := List.mem_map.mp hr
      exact ⟨hw' i, (hfit i).2⟩
    exact total_concave L hr hγ
  have hlim' : ∀ q ∈ half, Tendsto (fun z : (ι → ℝ) × (ℝ × ℝ) => total L (rowsOf seen z.1) γ z.2)
      ((𝓝 w ⊓ 𝓟 {w' | ∀ i, 0 < w' i}) ×ˢ 𝓝 q) (𝓝 (total L (rowsOf seen w) γ q)) := fun q hq =>
    (hlim q hq).mono_left (Filter.prod_mono inf_le_left le_rfl)
  have h1 := best_stable isOpen_half hq₀ htop hlim' hF univ_mem hc'
  have h2 := ((hlim' q₀ hq₀).comp (tendsto_id.prodMk tendsto_const_nhds)).eventually (lt_mem_nhds hc)
  have h3 := eventually_inf_principal.mp (h1.and h2)
  filter_upwards [h3] with w' h4 hw' v' hv'
  obtain ⟨a1, a2⟩ := h4 hw'
  obtain ⟨q', hq', htop', rfl⟩ := hv'
  have hH : Highest (total L (rowsOf seen w') γ) half q' := ⟨hq', fun q hq => by
    rcases eq_or_ne q q' with rfl | hne
    · exact le_rfl
    · exact (htop' q hq hne).le⟩
  exact ⟨lt_of_lt_of_le a2 (hH.2 q₀ hq₀), (a1.1 q' hH).2⟩

/-- `K` peaks of the log-likelihood in the offset, `a` and `b`, at different offsets before `x₁`. -/
def Peaks (L : FirstPageLaw.Law) (rows : List OffRow) (x₁ : ℝ) (K : ℕ) : Prop :=
  ∃ γ : ℕ → ℝ, ∃ q : ℕ → ℝ × ℝ, (∀ i < K, ∀ j < K, i < j → γ i < γ j) ∧ ∀ j < K, γ j < x₁ ∧ q j ∈ half ∧
    IsLocalMax (fun z : ℝ × (ℝ × ℝ) => total L rows z.1 z.2) (γ j, q j)

/-- A zigzag of the weights `w`, some of which can be 0, gives as many peaks for all weights above 0 near them. -/
lemma peaks_near {seen : ι → Seen} {w : ι → ℝ} {x₁ : ℝ} (hfit : ∀ i, (⟨seen i, 1⟩ : OffRow).Fits x₁)
    (hhas : ∃ i, seen i = .failedAt x₁) (hnot : ¬∃ t, ∀ i, Explains t ⟨seen i, 1⟩) {P : ℝ → ℝ} (hP : ∀ γ < x₁, Held L seen w γ (P γ))
    {K : ℕ} {l m : ℕ → ℝ} (hz : ∀ j < K, l j < m j ∧ m j < l (j + 1) ∧ P (l j) < P (m j) ∧ P (l (j + 1)) < P (m j)) (hK : l K < x₁) :
    ∀ᶠ w' in 𝓝 w, (∀ i, 0 < w' i) → Peaks L (rowsOf seen w') x₁ K := by
  have ord := zig_order (K := K) fun j hj => ⟨(hz j hj).1, (hz j hj).2.1⟩
  have key : ∀ᶠ w' in 𝓝 w, ∀ j ∈ Finset.range K, (∀ i, 0 < w' i) → ∀ v₀ v₁ v₂, Held L seen w' (l j) v₀ → Held L seen w' (m j) v₁ →
      Held L seen w' (l (j + 1)) v₂ → v₀ < v₁ ∧ v₂ < v₁ := by
    refine (Finset.eventually_all _).mpr fun j hj => ?_
    have hj := Finset.mem_range.mp hj
    obtain ⟨a1, a2, a3, a4⟩ := hz j hj
    have p2 : l (j + 1) < x₁ := (ord (j + 1) hj).trans_lt hK
    have p1 : m j < x₁ := a2.trans p2
    have p0 : l j < x₁ := a1.trans p1
    obtain ⟨u, hu1, hu2⟩ := exists_between (max_lt a3 a4)
    filter_upwards [held_near p0 hfit (hP _ p0) (sub_one_lt _) ((le_max_left _ _).trans_lt hu1),
      held_near p2 hfit (hP _ p2) (sub_one_lt _) ((le_max_right _ _).trans_lt hu1),
      held_near p1 hfit (hP _ p1) hu2 (lt_add_one _)] with w' b1 b2 b3 hw' v₀ v₁ v₂ h0 h1 h2
    exact ⟨(b1 hw' v₀ h0).2.trans (b3 hw' v₁ h1).1, (b2 hw' v₂ h2).2.trans (b3 hw' v₁ h1).1⟩
  filter_upwards [key] with w' hkey hw'
  have hr : ∀ r ∈ rowsOf seen w', r.Fits x₁ := by
    intro r hr
    obtain ⟨i, -, rfl⟩ := List.mem_map.mp hr
    exact ⟨hw' i, (hfit i).2⟩
  have mem (i : ι) : (⟨seen i, w' i⟩ : OffRow) ∈ rowsOf seen w' := List.mem_map.mpr ⟨i, by simp, rfl⟩
  obtain ⟨p, hp⟩ := offset_one_best L hr (by obtain ⟨i, hi⟩ := hhas; exact ⟨_, mem i, hi⟩)
    fun ⟨t, ht⟩ => hnot ⟨t, fun i => by have h := ht _ (mem i); exact h⟩
  have hprof := profile_continuous isOpen_Iio isOpen_half (total_continuous L hr) (fun _ hγ => total_concave L hr hγ) hp
  have held {γ : ℝ} (hγ : γ < x₁) : Held L seen w' γ (total L (rowsOf seen w') γ (p γ)) := ⟨p γ, (hp γ hγ).1, (hp γ hγ).2, rfl⟩
  have each : ∀ j, ∃ γ, j < K → γ ∈ Ioo (l j) (l (j + 1)) ∧ γ < x₁ ∧
      IsLocalMax (fun z : ℝ × (ℝ × ℝ) => total L (rowsOf seen w') z.1 z.2) (γ, p γ) := by
    intro j
    by_cases hj : j < K
    · obtain ⟨a1, a2, -, -⟩ := hz j hj
      have hsub : Icc (l j) (l (j + 1)) ⊆ Iio x₁ := fun t ht => (ht.2.trans (ord (j + 1) hj)).trans_lt hK
      have hm : m j ∈ Icc (l j) (l (j + 1)) := ⟨a1.le, a2.le⟩
      have hl0 := hsub (left_mem_Icc.mpr (a1.trans a2).le)
      have hl1 := hsub (right_mem_Icc.mpr (a1.trans a2).le)
      obtain ⟨a3, a4⟩ := hkey j (Finset.mem_range.mpr hj) hw' _ _ _ (held hl0) (held (hsub hm)) (held hl1)
      obtain ⟨γ, hγ, htop⟩ := isCompact_Icc.exists_isMaxOn ⟨m j, hm⟩ (hprof.mono hsub)
      have h1 := htop hm
      simp only [mem_ofPred_eq] at h1
      have hin : γ ∈ Ioo (l j) (l (j + 1)) :=
        ⟨lt_of_le_of_ne hγ.1 fun he => by rw [← he] at h1; linarith, lt_of_le_of_ne hγ.2 fun he => by rw [he] at h1; linarith⟩
      exact ⟨γ, fun _ => ⟨hin, hsub hγ, peak_of_profile isOpen_half hp (Ioo_subset_Icc_self.trans hsub) hin
        fun x hx => htop (Ioo_subset_Icc_self hx)⟩⟩
    · exact ⟨0, fun hc => absurd hc hj⟩
  choose γ hγ using each
  refine ⟨γ, fun j => p (γ j), fun i hi j hj hij => ?_, fun j hj => ⟨(hγ j hj).2.1, (hp _ (hγ j hj).2.1).1, (hγ j hj).2.2⟩⟩
  have h1 := (hγ i hi).1.2
  have h2 := (hγ j hj).1.1
  have h3 : l (i + 1) ≤ l j := zig_order (K := j) (fun k hk => ⟨(hz k (hk.trans hj)).1, (hz k (hk.trans hj)).2.1⟩) (i + 1) hij
  linarith

/-- Multiplying all weights by one number above 0 moves no peak. -/
lemma peaks_scale {seen : ι → Seen} {w : ι → ℝ} {x₁ M : ℝ} (hM : 0 < M) {K : ℕ} (h : Peaks L (rowsOf seen w) x₁ K) :
    Peaks L (rowsOf seen fun i => M * w i) x₁ K := by
  obtain ⟨γ, q, h1, h2⟩ := h
  refine ⟨γ, q, h1, fun j hj => ⟨(h2 j hj).1, (h2 j hj).2.1, ?_⟩⟩
  have e (z : ℝ × (ℝ × ℝ)) : total L (rowsOf seen fun i => M * w i) z.1 z.2 = M * total L (rowsOf seen w) z.1 z.2 := by
    rw [total_rowsOf, total_rowsOf, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  have e' := e (γ j, q j)
  simp only at e'
  filter_upwards [(h2 j hj).2.2] with z hz
  rw [e, e']; exact mul_le_mul_of_nonneg_left hz hM.le

/-! ## Whole counts, and running units -/

/-- The data of a zigzag, with `K` more units that can still be running at the ages `u`: whole counts and as many peaks. -/
theorem whole_counts {β₀ x₁ : ℝ} {D : List (ℝ × ℝ)} (h : Sample x₁ D) {K : ℕ} (hZ : Zigzag L β₀ x₁ D K) (k : ℕ) (u : Fin k → ℝ) :
    ∃ c : Fin D.length → ℕ, (∀ i, 0 < c i) ∧
      Peaks L (rowsOf (Sum.elim (fun i => .failedAt (D.get i).1) fun j => .running (u j))
        (Sum.elim (fun i => (c i : ℝ)) fun _ : Fin k => 1)) x₁ K := by
  set seen : Fin D.length ⊕ Fin k → Seen := Sum.elim (fun i => .failedAt (D.get i).1) fun j => .running (u j) with hseen
  set w : Fin D.length ⊕ Fin k → ℝ := Sum.elim (fun i => (D.get i).2) fun _ => 0 with hw
  obtain ⟨l, m, hz, hK, -⟩ := hZ
  have same (γ : ℝ) (q : ℝ × ℝ) : total L (rowsOf seen w) γ q = exact L D γ q := by
    rw [total_rowsOf, Fintype.sum_sum_type, exact_sum]
    simp only [hw, hseen, Sum.elim_inl, Sum.elim_inr, zero_mul, Finset.sum_const_zero, add_zero]
    rw [← Fin.sum_univ_fun_getElem D fun p => p.2 * one L p.1 γ q]
    exact Finset.sum_congr rfl fun i _ => by simp only [rowVal, one, one_mul]; rfl
  have hP : ∀ γ < x₁, Held L seen w γ (prof L D γ) := fun γ hγ => by
    obtain ⟨a, b⟩ := best_spec L h γ hγ
    exact ⟨best L D γ, a, fun q hq hne => by rw [same, same]; exact b q hq hne, same _ _⟩
  have hfit : ∀ i, (⟨seen i, 1⟩ : OffRow).Fits x₁ := by
    rintro (i | j)
    · exact ⟨one_pos, h.first _ (List.get_mem _ _)⟩
    · exact ⟨one_pos, trivial⟩
  have hhas : ∃ i, seen i = .failedAt x₁ := by
    obtain ⟨p, hp, e⟩ := h.isAge
    obtain ⟨i, hi⟩ := List.get_of_mem hp
    exact ⟨Sum.inl i, by rw [hseen, Sum.elim_inl, hi, e]⟩
  have hnot : ¬∃ t, ∀ i, Explains t (⟨seen i, 1⟩ : OffRow) := by
    rintro ⟨t, ht⟩
    refine h.not_one ⟨t, fun r hr => ?_⟩
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
    obtain ⟨i, rfl⟩ := List.get_of_mem hp
    exact ht (Sum.inl i)
  -- the counts `⌈M n⌉` over `M`, and 1 over `M` for a running unit
  let w' : ℝ → Fin D.length ⊕ Fin k → ℝ := fun M => Sum.elim (fun i => (⌈(D.get i).2 * M⌉₊ : ℝ) / M) fun _ => 1 / M
  have hw' : Tendsto w' atTop (𝓝 w) := by
    refine tendsto_pi_nhds.mpr ?_
    rintro (i | j)
    · exact tendsto_nat_ceil_mul_div_atTop (h.pos _ (List.get_mem _ _)).le
    · exact tendsto_const_nhds.div_atTop tendsto_id
  obtain ⟨M, h1, hM⟩ := ((hw'.eventually (peaks_near (L := L) hfit hhas hnot hP hz hK)).and (eventually_gt_atTop 0)).exists
  have hc (i : Fin D.length) : 0 < ⌈(D.get i).2 * M⌉₊ := Nat.ceil_pos.mpr (mul_pos (h.pos _ (List.get_mem _ _)) hM)
  have h2 := peaks_scale hM (h1 (by
    rintro (i | j)
    · exact div_pos (Nat.cast_pos.mpr (hc i)) hM
    · exact one_div_pos.mpr hM))
  refine ⟨fun i => ⌈(D.get i).2 * M⌉₊, hc, ?_⟩
  convert h2 using 3 with i
  rcases i with i | j
  · simp only [w', Sum.elim_inl]; field_simp
  · simp only [w', Sum.elim_inr]; field_simp

/-! ## Data for any number of peaks -/

/-- Two failures one unit of time apart. -/
def two : List (ℝ × ℝ) := [(0, 1), (1, 1)]

lemma two_sample : Sample 0 two where
  pos p hp := by fin_cases hp <;> exact one_pos
  first p hp := by fin_cases hp <;> simp
  isAge := ⟨(0, 1), by simp [two], rfl⟩
  other := ⟨(1, 1), by simp [two], by simp⟩

/-- `K` peaks, and one more age for each. -/
lemma grow {β₀ : ℝ} (hL : Bends L β₀) {x₀ : ℝ} {D₀ : List (ℝ × ℝ)} (h : Sample x₀ D₀) (hd : (D₀.map Prod.fst).Nodup)
    (hZ : Zigzag L β₀ x₀ D₀ 0) (K : ℕ) :
    ∃ x₁ D, Sample x₁ D ∧ (D.map Prod.fst).Nodup ∧ D.length = D₀.length + K ∧ Zigzag L β₀ x₁ D K := by
  induction K with
  | zero => exact ⟨x₀, D₀, h, hd, rfl, hZ⟩
  | succ K ih =>
    obtain ⟨x₁, D, h1, h2, h3, h4⟩ := ih
    obtain ⟨x, hx, r, hr, hZ'⟩ := one_more hL h1 h4
    refine ⟨x, (x, r) :: D, h1.cons hx hr, ?_, by simp only [List.length_cons, h3]; ring, hZ'⟩
    rw [List.map_cons, List.nodup_cons]
    refine ⟨fun hm => ?_, h2⟩
    obtain ⟨p, hp, e⟩ := List.mem_map.mp hm
    have := h1.first p hp; simp only at e; linarith

/-- A LogNormal on failures at `K + 2` ages. -/
lemma lognormal_data (K : ℕ) : ∃ x₁ D, Sample x₁ D ∧ (D.map Prod.fst).Nodup ∧ D.length = K + 2 ∧ Zigzag N 0 x₁ D K := by
  have hZ : Zigzag N 0 0 two 0 := by
    obtain ⟨x, hx, hup⟩ := normal_climb two_sample (show (-1 : ℝ) < 0 by norm_num) (prof N two (-1))
    exact ⟨fun _ => -1, fun _ => 0, fun j hj => absurd hj (Nat.not_lt_zero j), by norm_num, x, hx, hup,
      (best_spec N two_sample x hx.2).1⟩
  obtain ⟨x₁, D, a, b, c, d⟩ := grow normal_bends two_sample (by simp [two]) hZ K
  exact ⟨x₁, D, a, b, by rw [c]; simp [two]; ring, d⟩

/-- Two failures at 0 and 1 on the log scale. -/
noncomputable def E : List (ℝ × ℝ) := [(1, 1), (exp 1, 1)]

/-- Far before two failures the best shape is as large as one likes. -/
lemma far_shape (L : FirstPageLaw.Law) : ∃ x < 0, 1 < (best L two x).2 := by
  have h1e : (1 : ℝ) < exp 1 := by have := add_one_lt_exp (one_ne_zero (α := ℝ)); linarith
  have hE : Sample 1 E := by
    refine ⟨fun p hp => ?_, fun p hp => ?_, ⟨(1, 1), by simp [E], rfl⟩, ⟨(exp 1, 1), by simp [E], h1e.ne'⟩⟩
    · fin_cases hp <;> exact one_pos
    · fin_cases hp
      · exact le_rfl
      · exact h1e.le
  obtain ⟨hb, htop⟩ := best_spec L hE 0 (show (0 : ℝ) < 1 by norm_num)
  set q₀ := best L E 0 with hq₀
  have hb : 0 < q₀.2 := hb
  -- an offset so far off that the two are near on the log scale
  have hlim : Tendsto (fun t : ℝ => log (1 + 1 / t)) atTop (𝓝 0) := by
    have h1 : Tendsto (fun t : ℝ => 1 + 1 / t) atTop (𝓝 1) := by
      simpa using (tendsto_const_nhds (x := (1 : ℝ))).div_atTop tendsto_id |>.const_add 1
    simpa using h1.log one_ne_zero
  obtain ⟨t, ht1, ht⟩ := ((hlim.eventually (gt_mem_nhds hb)).and (eventually_gt_atTop 0)).exists
  have ht : 0 < t := ht
  set δ := log (1 + 1 / t) with hδ
  have hδ0 : 0 < δ := log_pos (by have := one_div_pos.mpr ht; linarith)
  refine ⟨-t, by linarith, ?_⟩
  have hx : (-t : ℝ) < 0 := by linarith
  have e2 : log (1 - -t) = log t + δ := by
    rw [hδ, ← log_mul ht.ne' (by positivity)]; congr 1; field_simp; ring
  have link (q : ℝ × ℝ) (hq : 0 < q.2) :
      exact L two (-t) q = exact L E 0 (q.1 - q.2 * log t, q.2 * δ) - 2 * log δ - 2 * log t - δ + 1 := by
    simp only [exact_sum, two, E, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, one, e2, sub_zero, log_one, log_exp]
    rw [log_mul hq.ne' hδ0.ne', show (0 : ℝ) - -t = t by ring, show q.2 * log t - q.1 = q.2 * δ * 0 - (q.1 - q.2 * log t) by ring,
      show q.2 * (log t + δ) - q.1 = q.2 * δ * 1 - (q.1 - q.2 * log t) by ring]
    ring
  obtain ⟨hB, hBtop⟩ := best_spec L two_sample (-t) hx
  set q₁ := best L two (-t) with hq₁
  have hB : 0 < q₁.2 := hB
  -- the best at the two scales is one
  have same : q₁.2 * δ = q₀.2 := by
    by_contra hne
    have h2 := htop (q₁.1 - q₁.2 * log t, q₁.2 * δ) (mul_pos hB hδ0) fun hc => hne (congrArg Prod.snd hc)
    let q₂ : ℝ × ℝ := (q₀.1 + q₀.2 / δ * log t, q₀.2 / δ)
    have hq₂ : 0 < q₂.2 := div_pos hb hδ0
    have h3 : exact L two (-t) q₂ ≤ exact L two (-t) q₁ := (best_spec L two_sample).le hx hq₂
    rw [link q₂ hq₂, link q₁ hB] at h3
    have e : (q₂.1 - q₂.2 * log t, q₂.2 * δ) = q₀ := by
      ext
      · simp only [q₂]; ring
      · simp only [q₂]; field_simp
    rw [e] at h3; linarith
  have : δ < q₁.2 * δ := by rw [same]; exact ht1
  by_contra hn
  nlinarith [not_lt.mp hn]

lemma tame_data (hL : Tame L) (K : ℕ) : ∃ x₁ D, Sample x₁ D ∧ (D.map Prod.fst).Nodup ∧ Zigzag L 1 x₁ D K := by
  obtain ⟨x, hx, hb⟩ := far_shape L
  obtain ⟨r, hr, hZ⟩ := first_low (tame_bends hL) two_sample hx hb
  have hd : (((x, r) :: two).map Prod.fst).Nodup := by simp [two, hx.ne, (hx.trans one_pos).ne]
  obtain ⟨x₁, D, a, b, -, d⟩ := grow (tame_bends hL) (two_sample.cons hx hr) hd hZ K
  exact ⟨x₁, D, a, b, d⟩

/-! ## In the package's parameters -/

/-- The log-likelihood of the package's family is `total` at the `(a, b)` of its parameters. -/
lemma lik_is {F f : ℝ → ℝ} {q : ℝ × ℝ} (hq : 0 < q.2) (hF : ∀ w, F w = byAge L w q)
    (hf : ∀ w, 0 < w → f w = q.2 * L.φ (q.2 * log w - q.1) / w) {rows : List OffRow} {x₁ γ : ℝ} (hr : ∀ r ∈ rows, r.Fits x₁)
    (hγ : γ < x₁) : offLik F f rows γ = total L rows γ q := by
  unfold offLik total
  congr 1
  refine List.map_congr_left fun r hrm => ?_
  obtain ⟨-, h⟩ := hr r hrm
  obtain ⟨seen, n⟩ := r
  cases seen with
  | failedAt x =>
    have hw : 0 < x - γ := by have : x₁ ≤ x := h; linarith
    have hφ := L.φ_pos (q.2 * log (x - γ) - q.1)
    simp only [seenChance, rowVal, hf _ hw]
    rw [log_div (mul_pos hq hφ).ne' hw.ne', log_mul hq.ne' hφ.ne', FirstPageLaw.Law.φ, log_exp]
  | running x => simp only [seenChance, rowVal, hF]
  | failedBy x => simp only [seenChance, rowVal, hF]
  | failedBetween a b => simp only [seenChance, rowVal, hF]

lemma weib_lik {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) {rows : List OffRow} {x₁ γ : ℝ} (hr : ∀ r ∈ rows, r.Fits x₁)
    (hγ : γ < x₁) : offLik (weibF alpha beta) (weibf alpha beta) rows γ = total (stdLaw .smallest) rows γ (beta * log alpha, beta) := by
  refine lik_is (q := (beta * log alpha, beta)) hb (fun w => ?_) (fun w hw => ?_) hr hγ
  · rcases le_or_gt w 0 with h | h
    · rw [weibF, byAge, ite_eq_left h, ite_eq_left h]
    · rw [byAge_of_pos _ h, ← (weibull_is ha h).1, lineF, show beta * log w - beta * log alpha = -(beta * log alpha) + beta * log w by ring]
      rfl
  · rw [← (weibull_is ha hw).2, stdLaw_φ, linef, Axis.J, Axis.y,
      show beta * log w - beta * log alpha = -(beta * log alpha) + beta * log w by ring]
    ring

lemma logl_lik {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) {rows : List OffRow} {x₁ γ : ℝ} (hr : ∀ r ∈ rows, r.Fits x₁)
    (hγ : γ < x₁) : offLik (loglF alpha beta) (loglf alpha beta) rows γ = total (stdLaw .logistic) rows γ (beta * log alpha, beta) := by
  refine lik_is (q := (beta * log alpha, beta)) hb (fun w => ?_) (fun w hw => ?_) hr hγ
  · rcases le_or_gt w 0 with h | h
    · rw [loglF, byAge, ite_eq_left h, ite_eq_left h]
    · rw [byAge_of_pos _ h, ← (loglogistic_is ha h).1, lineF, show beta * log w - beta * log alpha = -(beta * log alpha) + beta * log w by ring]
      rfl
  · rw [← (loglogistic_is ha hw).2, stdLaw_φ, linef, Axis.J, Axis.y,
      show beta * log w - beta * log alpha = -(beta * log alpha) + beta * log w by ring]
    ring

/-- The log-likelihood has at least `K` peaks: local maxima in the offset and the two parameters `θ`, both of them in `T`, at
`K` different offsets, all before the first failure `x₁`. -/
def HasPeaks (F f : ℝ → ℝ → ℝ → ℝ) (T : Set (ℝ × ℝ)) (rows : List OffRow) (x₁ : ℝ) (K : ℕ) : Prop :=
  ∃ γ : ℕ → ℝ, ∃ θ : ℕ → ℝ × ℝ, (∀ i < K, ∀ j < K, i < j → γ i < γ j) ∧ ∀ j < K, γ j < x₁ ∧ θ j ∈ T ∧
    IsLocalMax (fun z : ℝ × (ℝ × ℝ) => offLik (F z.2.1 z.2.2) (f z.2.1 z.2.2) rows z.1) (γ j, θ j)

/-- A scale and a shape above 0. -/
def scaleShape : Set (ℝ × ℝ) := {θ | 0 < θ.1 ∧ 0 < θ.2}

lemma peaks_scaleShape {F f : ℝ → ℝ → ℝ → ℝ} {rows : List OffRow} {x₁ : ℝ}
    (hlik : ∀ alpha beta γ, 0 < alpha → 0 < beta → γ < x₁ → offLik (F alpha beta) (f alpha beta) rows γ = total L rows γ (beta * log alpha, beta))
    {K : ℕ} (h : Peaks L rows x₁ K) : HasPeaks F f scaleShape rows x₁ K := by
  obtain ⟨γ, q, h1, h2⟩ := h
  refine ⟨γ, fun j => (exp ((q j).1 / (q j).2), (q j).2), h1, fun j hj => ⟨(h2 j hj).1, ⟨exp_pos _, (h2 j hj).2.1⟩, ?_⟩⟩
  obtain ⟨hγ, hb, hloc⟩ := h2 j hj
  have hb : 0 < (q j).2 := hb
  have ha := exp_pos ((q j).1 / (q j).2)
  have e : ((q j).2 * log (exp ((q j).1 / (q j).2)), (q j).2) = q j := by ext <;> simp only [log_exp]; field_simp
  have hc : ContinuousAt (fun z : ℝ × (ℝ × ℝ) => (z.1, (z.2.2 * log z.2.1, z.2.2))) (γ j, (exp ((q j).1 / (q j).2), (q j).2)) := by
    refine continuousAt_fst.prodMk (ContinuousAt.prodMk ((by fun_prop : ContinuousAt (fun z : ℝ × (ℝ × ℝ) => z.2.2) _).mul
      (ContinuousAt.log (by fun_prop) ha.ne')) (by fun_prop))
  have h3 : ∀ᶠ z in 𝓝 ((γ j, (exp ((q j).1 / (q j).2), (q j).2)) : ℝ × (ℝ × ℝ)),
      total L rows z.1 (z.2.2 * log z.2.1, z.2.2) ≤ total L rows (γ j) (q j) := by
    have hloc' := hloc
    unfold IsLocalMax IsMaxFilter at hloc'
    rw [← e] at hloc'
    have := hc.eventually hloc'
    simp only [e] at this; exact this
  have o1 : ∀ᶠ z in 𝓝 ((γ j, (exp ((q j).1 / (q j).2), (q j).2)) : ℝ × (ℝ × ℝ)), z.1 < x₁ :=
    (continuous_fst.tendsto _).eventually (gt_mem_nhds hγ)
  have o2 : ∀ᶠ z in 𝓝 ((γ j, (exp ((q j).1 / (q j).2), (q j).2)) : ℝ × (ℝ × ℝ)), 0 < z.2.1 :=
    (continuous_snd.fst.tendsto _).eventually (lt_mem_nhds ha)
  have o3 : ∀ᶠ z in 𝓝 ((γ j, (exp ((q j).1 / (q j).2), (q j).2)) : ℝ × (ℝ × ℝ)), 0 < z.2.2 :=
    (continuous_snd.snd.tendsto _).eventually (lt_mem_nhds hb)
  filter_upwards [h3, o1, o2, o3] with z a1 a2 a3 a4
  rw [hlik _ _ _ a3 a4 a2, hlik _ _ _ ha hb hγ, e]; exact a1

/-- A spread above 0. -/
def placeSpread : Set (ℝ × ℝ) := {θ | 0 < θ.2}

lemma peaks_placeSpread {rows : List OffRow} {x₁ : ℝ} (hr : ∀ r ∈ rows, r.Fits x₁) {K : ℕ} (h : Peaks N rows x₁ K) :
    HasPeaks lognF lognf placeSpread rows x₁ K := by
  obtain ⟨γ, q, h1, h2⟩ := h
  refine ⟨γ, fun j => ((q j).1 / (q j).2, 1 / (q j).2), h1, fun j hj => ⟨(h2 j hj).1, show 0 < 1 / (q j).2 from one_div_pos.mpr (h2 j hj).2.1, ?_⟩⟩
  obtain ⟨hγ, hb, hloc⟩ := h2 j hj
  have hb : 0 < (q j).2 := hb
  have hs := one_div_pos.mpr hb
  have e : ((q j).1 / (q j).2 / (1 / (q j).2), 1 / (1 / (q j).2)) = q j := by ext <;> simp [hb.ne']
  have hc : ContinuousAt (fun z : ℝ × (ℝ × ℝ) => (z.1, (z.2.1 / z.2.2, 1 / z.2.2))) (γ j, ((q j).1 / (q j).2, 1 / (q j).2)) :=
    continuousAt_fst.prodMk (ContinuousAt.prodMk (ContinuousAt.div (by fun_prop) (by fun_prop) hs.ne')
      (ContinuousAt.div (by fun_prop) (by fun_prop) hs.ne'))
  have h3 : ∀ᶠ z in 𝓝 ((γ j, ((q j).1 / (q j).2, 1 / (q j).2)) : ℝ × (ℝ × ℝ)),
      total N rows z.1 (z.2.1 / z.2.2, 1 / z.2.2) ≤ total N rows (γ j) (q j) := by
    have hloc' := hloc
    unfold IsLocalMax IsMaxFilter at hloc'
    rw [← e] at hloc'
    have := hc.eventually hloc'
    simp only [e] at this; exact this
  have o1 : ∀ᶠ z in 𝓝 ((γ j, ((q j).1 / (q j).2, 1 / (q j).2)) : ℝ × (ℝ × ℝ)), z.1 < x₁ :=
    (continuous_fst.tendsto _).eventually (gt_mem_nhds hγ)
  have o3 : ∀ᶠ z in 𝓝 ((γ j, ((q j).1 / (q j).2, 1 / (q j).2)) : ℝ × (ℝ × ℝ)), 0 < z.2.2 :=
    (continuous_snd.snd.tendsto _).eventually (lt_mem_nhds hs)
  filter_upwards [h3, o1, o3] with z a1 a2 a4
  rw [lognormal_total hr a2 a4, lognormal_total hr hγ hs, e]; exact a1

/-! ## The theorems -/

/-- `c i` failures at the age `x i`, for `n` ages. -/
noncomputable def failures {n : ℕ} (x : Fin n → ℝ) (c : Fin n → ℕ) : List OffRow := rowsOf (fun i => .failedAt (x i)) fun i => (c i : ℝ)

/-- The same, and one unit last seen running at each of the ages `u`. -/
noncomputable def withRunning {n k : ℕ} (x : Fin n → ℝ) (c : Fin n → ℕ) (u : Fin k → ℝ) : List OffRow :=
  rowsOf (Sum.elim (fun i => .failedAt (x i)) fun j => .running (u j)) (Sum.elim (fun i => (c i : ℝ)) fun _ => 1)

lemma withRunning_fits {n k : ℕ} {x : Fin n → ℝ} {c : Fin n → ℕ} (hc : ∀ i, 0 < c i) (u : Fin k → ℝ) {x₁ : ℝ} (hx : ∀ i, x₁ ≤ x i) :
    ∀ r ∈ withRunning x c u, r.Fits x₁ := by
  intro r hr
  obtain ⟨i, -, rfl⟩ := List.mem_map.mp hr
  rcases i with i | j
  · exact ⟨Nat.cast_pos.mpr (hc i), hx i⟩
  · exact ⟨one_pos, trivial⟩

lemma no_running {n : ℕ} (x : Fin n → ℝ) (c : Fin n → ℕ) (u : Fin 0 → ℝ) (F f : ℝ → ℝ) (γ : ℝ) :
    offLik F f (withRunning x c u) γ = offLik F f (failures x c) γ := by
  unfold offLik withRunning failures rowsOf
  rw [List.map_map, List.map_map, Finset.sum_map_toList, Finset.sum_map_toList, Fintype.sum_sum_type]
  simp only [Function.comp, Sum.elim_inl, Finset.univ_eq_empty, Finset.sum_empty, add_zero]

/-- Peaks of the data of a zigzag, whole counts, `k` running units at the ages `u`. -/
lemma sample_peaks {β₀ x₁ : ℝ} {D : List (ℝ × ℝ)} (h : Sample x₁ D) (hd : (D.map Prod.fst).Nodup) {K : ℕ} (hZ : Zigzag L β₀ x₁ D K)
    {k : ℕ} (u : Fin k → ℝ) : ∃ x : Fin D.length → ℝ, ∃ c : Fin D.length → ℕ, Function.Injective x ∧ (∀ i, 0 < c i) ∧
      (∀ i, x₁ ≤ x i) ∧ (∃ i, x i = x₁) ∧ Peaks L (withRunning x c u) x₁ K := by
  obtain ⟨c, hc, hP⟩ := whole_counts h hZ k u
  refine ⟨fun i => (D.get i).1, c, fun i j hij => ?_, hc, fun i => h.first _ (List.get_mem _ _), ?_, hP⟩
  · have := List.nodup_iff_injective_get.mp hd (a₁ := i.cast (by simp)) (a₂ := j.cast (by simp)) (by simpa using hij)
    simpa [Fin.ext_iff] using this
  · obtain ⟨p, hp, e⟩ := h.isAge
    obtain ⟨i, hi⟩ := List.get_of_mem hp
    exact ⟨i, by simp only [hi, e]⟩

/-- **Theorem 7** of offsets_mixtures.rst. For every `K` there are exact failures at `K + 2` different ages, whole counts of
them, on which a LogNormal with an offset has at least `K` peaks. -/
theorem lognormal_offset_many_peaks (K : ℕ) : ∃ x : Fin (K + 2) → ℝ, ∃ c : Fin (K + 2) → ℕ, ∃ x₁, Function.Injective x ∧
    (∀ i, 0 < c i) ∧ (∀ i, x₁ ≤ x i) ∧ (∃ i, x i = x₁) ∧ HasPeaks lognF lognf placeSpread (failures x c) x₁ K := by
  obtain ⟨x₁, D, h, hd, hlen, hZ⟩ := lognormal_data K
  obtain ⟨x, c, h1, h2, h3, h4, h5⟩ := sample_peaks h hd hZ (Fin.elim0 : Fin 0 → ℝ)
  have h6 := peaks_placeSpread (withRunning_fits h2 _ h3) h5
  have h7 : HasPeaks lognF lognf placeSpread (failures x c) x₁ K := by
    unfold HasPeaks at h6 ⊢; simpa only [no_running] using h6
  revert x c
  rw [hlen]
  exact fun x c h1 h2 h3 h4 _ _ h7 => ⟨x, c, x₁, h1, h2, h3, h4, h7⟩

/-- **Theorem 7a** of offsets_mixtures.rst for a Weibull: for every `K` there are exact failures alone, whole counts of them, on
which it has at least `K` peaks with an offset. -/
theorem weibull_offset_many_peaks (K : ℕ) : ∃ n, ∃ x : Fin n → ℝ, ∃ c : Fin n → ℕ, ∃ x₁, Function.Injective x ∧
    (∀ i, 0 < c i) ∧ (∀ i, x₁ ≤ x i) ∧ (∃ i, x i = x₁) ∧ HasPeaks weibF weibf scaleShape (failures x c) x₁ K := by
  obtain ⟨x₁, D, h, hd, hZ⟩ := tame_data weibull_tame K
  obtain ⟨x, c, h1, h2, h3, h4, h5⟩ := sample_peaks h hd hZ (Fin.elim0 : Fin 0 → ℝ)
  refine ⟨_, x, c, x₁, h1, h2, h3, h4, ?_⟩
  have h6 := peaks_scaleShape (F := weibF) (f := weibf) (fun _ _ _ ha hb hγ => weib_lik ha hb (withRunning_fits h2 _ h3) hγ) h5
  unfold HasPeaks at h6 ⊢; simpa only [no_running] using h6

/-- **Theorem 7a** for a LogLogistic. -/
theorem loglogistic_offset_many_peaks (K : ℕ) : ∃ n, ∃ x : Fin n → ℝ, ∃ c : Fin n → ℕ, ∃ x₁, Function.Injective x ∧
    (∀ i, 0 < c i) ∧ (∀ i, x₁ ≤ x i) ∧ (∃ i, x i = x₁) ∧ HasPeaks loglF loglf scaleShape (failures x c) x₁ K := by
  obtain ⟨x₁, D, h, hd, hZ⟩ := tame_data loglogistic_tame K
  obtain ⟨x, c, h1, h2, h3, h4, h5⟩ := sample_peaks h hd hZ (Fin.elim0 : Fin 0 → ℝ)
  refine ⟨_, x, c, x₁, h1, h2, h3, h4, ?_⟩
  have h6 := peaks_scaleShape (F := loglF) (f := loglf) (fun _ _ _ ha hb hγ => logl_lik ha hb (withRunning_fits h2 _ h3) hγ) h5
  unfold HasPeaks at h6 ⊢; simpa only [no_running] using h6

/-- **Theorem 6** of offsets_mixtures.rst: for every `K` there are exact failures, and `K` running units last seen before the
first of them, on which a Weibull with an offset has at least `K` peaks; and the same holds for a LogLogistic. -/
theorem running_offset_many_peaks (K : ℕ) :
    (∃ n, ∃ x : Fin n → ℝ, ∃ c : Fin n → ℕ, ∃ u : Fin K → ℝ, ∃ x₁, Function.Injective u ∧ (∀ i, 0 < c i) ∧ (∀ i, x₁ ≤ x i) ∧
      (∀ j, u j < x₁) ∧ HasPeaks weibF weibf scaleShape (withRunning x c u) x₁ K) ∧
    ∃ n, ∃ x : Fin n → ℝ, ∃ c : Fin n → ℕ, ∃ u : Fin K → ℝ, ∃ x₁, Function.Injective u ∧ (∀ i, 0 < c i) ∧ (∀ i, x₁ ≤ x i) ∧
      (∀ j, u j < x₁) ∧ HasPeaks loglF loglf scaleShape (withRunning x c u) x₁ K := by
  have ages (x₁ : ℝ) : Function.Injective (fun j : Fin K => x₁ - 1 - (j : ℝ)) ∧ ∀ j : Fin K, x₁ - 1 - (j : ℝ) < x₁ := by
    refine ⟨fun i j hij => ?_, fun j => by have : (0 : ℝ) ≤ (j : ℝ) := Nat.cast_nonneg _; linarith⟩
    have : (i : ℝ) = (j : ℝ) := by simp only at hij; linarith
    exact Fin.ext (Nat.cast_injective this)
  constructor
  · obtain ⟨x₁, D, h, hd, hZ⟩ := tame_data weibull_tame K
    obtain ⟨x, c, h1, h2, h3, h4, h5⟩ := sample_peaks h hd hZ fun j : Fin K => x₁ - 1 - (j : ℝ)
    exact ⟨_, x, c, _, x₁, (ages x₁).1, h2, h3, (ages x₁).2,
      peaks_scaleShape (F := weibF) (f := weibf) (fun _ _ _ ha hb hγ => weib_lik ha hb (withRunning_fits h2 _ h3) hγ) h5⟩
  · obtain ⟨x₁, D, h, hd, hZ⟩ := tame_data loglogistic_tame K
    obtain ⟨x, c, h1, h2, h3, h4, h5⟩ := sample_peaks h hd hZ fun j : Fin K => x₁ - 1 - (j : ℝ)
    exact ⟨_, x, c, _, x₁, (ages x₁).1, h2, h3, (ages x₁).2,
      peaks_scaleShape (F := loglF) (f := loglf) (fun _ _ _ ha hb hγ => logl_lik ha hb (withRunning_fits h2 _ h3) hγ) h5⟩

end Surpyval.OffsetsMixturesPeakCount

#print axioms Surpyval.OffsetsMixturesPeakCount.lognormal_offset_many_peaks
#print axioms Surpyval.OffsetsMixturesPeakCount.weibull_offset_many_peaks
#print axioms Surpyval.OffsetsMixturesPeakCount.loglogistic_offset_many_peaks
#print axioms Surpyval.OffsetsMixturesPeakCount.running_offset_many_peaks
