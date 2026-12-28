# Training cost and numerical verification in repeated surrogate assisted wing optimisation

## A reproducible comparison with finite difference and adjoint based direct search

Ml Aero project | Research manuscript draft | 23 November 2026

### Abstract

Fast surrogate inference does not by itself demonstrate that machine learning reduces aerodynamic optimisation cost. Training labels, model selection, solver verification and numerical sensitivity can change the comparison. This paper analyses a completed computational study of repeated prescribed-lift optimisation of an isolated rigid NACA 2412 wing. Span and nominal reference area are fixed at 2.4 m and 0.576 m²; taper and linear tip twist vary while incidence satisfies the lift requirement. Uniform and targeted polynomial ridge surrogates are compared with finite-difference and adjoint-based sequential quadratic programming. Three fresh training datasets and five optimiser seeds yield 4,500 method/request records and 270 workload summaries. Search and training use a 24 × 16 vortex-lattice mesh; all candidates are re-trimmed on a 40 × 24 reference, with a 48 × 32 audit covering every request for the first optimiser seed. Training generation, selection and loading are charged in each standalone comparison. Targeted models first satisfy every declared time, quality and mesh-sensitivity condition at the tested 50-request prefix across all 15 seed/dataset comparisons. Uniform models qualify at none of the tested prefixes because two narrowly exceed the paired mesh-sensitivity limit. At 100 requests, targeted models take 389.7–475.6 s before the common resolution charge, versus 581.2–941.1 s for finite-difference direct search and 1,092.0–1,269.1 s for adjoint-based direct search. Forward-evaluation savings against both directs occur in only 2/15 targeted comparisons. A separate 12-request pilot retains acceptable numerical quality but does not repay the allocated training cost. These findings support a conditional elapsed-time benefit for this implementation and workload, without establishing physical aerodynamic accuracy, global optimality or a general advantage of machine learning.

Keywords: aerodynamic optimisation; surrogate modelling; training cost; vortex lattice method; numerical verification; repeated design requests

## 1 Introduction

Aerodynamic optimisation repeatedly evaluates a numerical model while changing shape or operating conditions. A surrogate can make the search stage inexpensive, but obtaining its labels can require substantial simulation work. The relevant engineering question is therefore whether the complete surrogate workflow produces an acceptable verified design for less total computation than a credible direct alternative. The answer depends on the number of requests over which a model is reused, the quality of the direct formulation and the fidelity at which candidate quality is measured.

Response-surface optimisation has long addressed expensive black-box evaluations [1]. Efficient derivatives provide another route: control-theoretic aerodynamic design and subsequent coupled-derivative methods make gradient-based optimisation an essential comparator [2,5]. OpenAeroStruct and OpenMDAO make such comparisons accessible within a relatively inexpensive, differentiable wing model [3,4]. Low solver cost is useful here because it exposes overheads and verification expenses that can be hidden when each flow solution is very expensive. It also means that an apparent ML advantage must be interpreted carefully: a compact direct formulation can already be competitive.

The Ml Aero project began with continuous NACA airfoil geometry, XFOIL-labelled datasets and surrogate-assisted section search. Its later wing work asks a different question: after paying for a study-specific model, how many repeated prescribed-lift requests are needed before the surrogate competes with strong direct optimisers? The completed resolution-and-derivative campaign is the principal experiment analysed here. Earlier studies explain the development of the protocol, while a separate fresh-request pilot tests limited transfer beyond the original request sequence. Their timings are not pooled into one experiment.

Three distinctions govern the analysis. First, prediction error and optimisation usefulness are separate outcomes. Low average regression error does not guarantee that a proposed optimum has acceptable solver-verified drag. Second, numerical verification and physical validation are separate requirements. Agreement across meshes or vortex-lattice implementations cannot establish accuracy for separated, viscous or complete-aircraft flow. Third, elapsed time, forward evaluations, derivative batches and adjoint right-hand-side solves describe different costs. A method can consume more forward evaluations while taking less time.

The contribution is a documented comparison of reuse economics under explicit numerical and quality conditions. It combines geometry-grouped model assessment, two direct formulations, repeated optimiser and dataset seeds, bounded physical attempts, durable journals, several measured workload prefixes and a separate generalisation pilot. The method is deliberately narrow: two shape variables, one operating requirement, incompressible induced drag and one local implementation. No new surrogate architecture or universal break-even law is proposed.

## 2 Related research and position of this study

### 2.1 Surrogate optimisation and repeated use

Jones, Schonlau and Welch [1] introduced efficient global optimisation with response surfaces and a sampling criterion that balances promising predictions against uncertainty. That framework establishes why model construction and evaluation selection belong inside the optimisation algorithm. The present study instead builds compact reusable models before a repeated-request benchmark. Its targeted sampling is a training-only heuristic, and its final surrogate search does not implement Gaussian-process expected improvement.

Many-query aerodynamic prediction provides a natural setting for reuse. Liem, Mader and Martins [6] developed surrogate and mixture-of-experts approaches for aircraft mission analysis, where operating-point coverage matters. Their problem involves substantially different physics and intended outputs. The connection is the need to account for an offline approximation that serves multiple later evaluations, rather than a numerical speedup transferable to the present wing geometry.

Hasan, Redonnet and Zhongmin [7] studied ML-assisted transonic CRM wing optimisation using CFD-labelled data, boosted-tree predictors and a genetic search, followed by CFD assessment of proposed planforms. That is direct evidence that data-driven wing optimisation can be useful in a more demanding aerodynamic setting. It does not establish the present study's repeated-request threshold: solver fidelity, geometry, baseline algorithms and accounting scopes differ. Recent work by Zhang and Han [9] examines generative dimensionality reduction for surrogate optimisation of airfoil and CRM wing configurations. Its higher-dimensional geometric problem further illustrates why conclusions from a two-variable benchmark should remain bounded.

### 2.2 Sampling and model choice

Space-filling sampling provides a transparent starting point for simulation studies; Latin hypercube sampling was developed by McKay, Beckman and Conover [13]. The wing campaign compares uniform additions to a common initial sample with additions selected using bootstrap-committee disagreement weighted around predicted optima. Diaw and colleagues [8] provide independent motivation for optimiser-directed sampling and explicit surrogate validity checks in expensive simulations. Their online radial-basis-function framework and scientific application differ from the fixed polynomial models evaluated here.

Ridge regularisation addresses instability in correlated regression features [14]. Polynomial ridge models are appropriate candidates for this small, smooth study domain, but their success is not evidence that they dominate richer models in general. The separate broad-wing campaign compared polynomial and ensemble methods. Extra trees randomise tree construction [22], while gradient boosting builds additive predictive models through stagewise optimisation [23]. Those methods also appear in the earlier section workflow. They are contextual components of the project, not competitors in the primary repeated-request experiment.

Gradient-enhanced surrogates are a significant untested alternative. Bouhlel and Martins [10] exploit derivative information in kriging, while the surrogate modelling toolbox described by Bouhlel and colleagues [11] supports training and prediction derivatives. The present models use function values, although adjoint information is available to a direct competitor. Testing derivative-informed training would require charging derivative generation, fitting and verification, rather than assuming that this information is free.

### 2.3 Direct methods and numerical fidelity

Jameson's aerodynamic control formulation [2] and the unified derivative framework of Martins and Hwang [5] motivate a direct gradient-based benchmark. OpenAeroStruct combines a vortex-lattice aerodynamic model with derivative-capable optimisation infrastructure [3]; OpenMDAO organises coupled analyses and derivative computations [4]. Here only rigid-wing aerodynamics are used. Structural coupling, aeroelasticity and mission fuel burn are absent.

The direct algorithms use sequential least-squares programming as implemented in SciPy [16,25]. The surrogate objective is searched with differential evolution [15]. These are different optimisation strategies, so the comparison measures complete configured workflows rather than isolating a pure learning effect. An expensive direct parameterisation can bias such comparisons: the project therefore replaced an earlier nested lift-trim formulation with explicit incidence and a lift equality constraint, and retained both finite-difference and adjoint derivatives.

Forrester, Sóbester and Keane [12] show how multiple simulation fidelities can enter surrogate optimisation through correlated approximations. The current experiment does not fit a co-kriging or mesh-discrepancy model. It uses the same coarse search fidelity for all methods, then evaluates achieved candidate quality on larger meshes. Its use of multiple resolutions is an assessment policy, not a learned correction between meshes.

Celik and colleagues [19] describe formal reporting of discretisation uncertainty. The present two-grid sensitivity screens do not constitute a grid-convergence index or an asymptotic error estimate. Oberkampf and Trucano [20] distinguish numerical verification from comparison with physical observations; that distinction constrains every aerodynamic claim made here. Model selection also requires protection against optimistic evaluation [17]. Consequently, geometry groups remain separate across training, validation and test, and final model files are frozen before holdout scoring. The paired uncertainty analysis preserves the crossed seed/dataset structure, following the principle of separate row and column resampling discussed by Owen [18].

This literature review is a targeted narrative search conducted through 23 November 2026. It covers primary method papers, original application studies, author-hosted manuscripts and official implementation documentation. It is not an exhaustive systematic review, and it does not establish novelty priority. Where full text was unavailable, claims were restricted to accessible author or publisher records; the supplementary source register records access scope.

## 3 Computational problem and experimental methods

### 3.1 Geometry and aerodynamic scope

The system is a symmetric isolated rigid wing with NACA 2412 root and tip mean lines, zero sweep and zero dihedral. Full projected span b is 2.4 m and fixed nominal untwisted planform area S₀ is 0.576 m², giving aspect ratio AR = b²/S₀ = 10. The shape variables are taper λ = c_tip/c_root and linear tip twist τ. Root chord changes with taper to preserve nominal area:

$$ c_root = 2S₀ / [b(1 + λ)],     c_tip = λc_root.                         (1) $$

Taper is bounded by 0.3 ≤ λ ≤ 1.0 and tip twist by −4° ≤ τ ≤ 2°. Incidence α is bounded by −2° ≤ α ≤ 10°. The starting wing uses λ = 0.6 and τ = −2°. The recorded speed is 34.03 m/s and the Mach setting is 0.1, but the aerodynamic equations are incompressible. NACA thickness does not enter the circulation model. Neither XFOIL profile drag nor the installed broad-wing surrogate enters the primary induced-drag objective.

For each requested lift coefficient c, the computational problem is

$$ minimise C_Di(λ, τ, α),     subject to |C_L(λ, τ, α) − c| ≤ 10⁻⁵.       (2) $$

Requests lie in 0.4 ≤ c ≤ 0.6. This is aerodynamic lift matching, not whole-aircraft pitch trim. The model excludes profile and wave drag, stall, transition, separation, structures, control surfaces, fuselage and tail effects. Consequently, an induced-drag design is not a complete-aircraft optimum.

The solver's projected mesh area changes slightly under twist. Lift uses the fixed nominal reference area. Induced drag is converted consistently from the solver surface normalisation:

$$ C_Di,fixed = C_Di,surface S_mesh / S₀.                                  (3) $$

Exact geometry derivatives and derivatives of this conversion are propagated in the adjoint-based direct implementation. Without a common coefficient reference, a changing denominator could be mistaken for aerodynamic improvement.

### 3.2 Resolution policy

All training labels and all methods' design searches use 24 half-span panels by 16 chordwise panels. Before the complete benchmark, a reference-resolution screen re-evaluates 100 earlier request conditions, including the starting wing and earlier direct and surrogate candidates. Each design is lift-matched independently on 40 × 24 and 48 × 32 meshes. The selected pair must satisfy two declared limits: maximum absolute change of 0.0005 in the candidate/direct drag ratio, equivalent to 0.05 percentage points, and maximum absolute relative drag change of 0.005, equivalent to 0.5%.

The first pair passes and 40 × 24 becomes the primary verification mesh. Had it failed, the protocol specified a 48 × 32 versus 64 × 40 comparison; failure of both pairs would withhold the comparison claim. The screen reuses previously observed design conditions, so it is a controlled numerical prerequisite rather than untouched physical validation.

Every returned candidate is freshly lift-matched on the selected reference mesh. After the timed workload, a supplemental 48 × 32 audit covers all 100 requests for the first optimiser seed, all six surrogate models and both direct alternatives. The remaining four optimiser seeds have reference-mesh verification but no separate larger-mesh audit. The family-level resolution decision therefore depends on a first-seed audit applied to the complete comparison; it is not five independent fine-grid audits.

### 3.3 Training samples and predictors

Three sampling seeds, 81021, 81022 and 81023, generate fresh uniform/targeted model pairs. Each pair shares 20 initial training geometries. Uniform training adds 15 space-filling geometries; targeted training adds three batches of five geometries. Seven validation and eight test geometries complete each 50-geometry allocation. Every geometry receives labels at requested lift coefficients 0.4, 0.5 and 0.6. Thus each model has 105 intended training labels, 21 validation labels and 24 test labels. Multiple physical evaluations may be needed to obtain one lift-matched label.

Inputs are normalised taper, twist and requested lift. The model predicts lift-matched incidence and a transformed induced-drag target:

$$ y₁ = α_matched,     y₂ = log(C_Di / c²),     Ĉ_Di = c² exp(ŷ₂).         (4) $$

The transform imposes positive predicted drag and removes much of the quadratic lift dependence associated with induced drag. It is a target transformation; every fitted aerodynamic label comes from the numerical solver. No analytic surrogate-generated label is substituted for a physical attempt.

Degree-two and degree-three polynomial expansions are fitted with ridge regularisation 10⁻⁴ using scikit-learn [14,24]. Validation selects the degree using relative drag RMSE plus incidence RMSE divided by ten. The original validation requirements are relative drag RMSE no greater than 2% and incidence RMSE no greater than 0.2°. These regression gates are distinct from the much tighter 0.2% optimisation-quality criterion. All six selected models are frozen before final holdout scoring; there is no refit on validation or test data. Each model has a 520-forward-attempt label-generation cap, covering every split and unsuccessful attempt.

### 3.4 Targeted acquisition

A five-member committee is fitted by bootstrapping complete training geometry groups. Candidate selection considers a frozen pool of 1,024 shapes plus surrogate-predicted optima at the three training lift levels. The acquisition score combines maximum committee disagreement over those lift levels with a proximity weight around predicted optima. In normalised design coordinates u, its form is

$$ a(u) = max_c sd_k[ŷ₂,k(u,c)] {1 + 2 exp[−d²(u,U_opt)/0.04]}.           (5) $$

The algorithm selects five separated shapes per round, generally requiring a normalised distance of at least 0.05 from existing training shapes and excluding exact heldout geometries. Validation/test geometry coordinates are available for collision avoidance, but their aerodynamic labels do not enter fitting, disagreement or optimum prediction. Bootstrap disagreement is a selection heuristic, not a calibrated posterior uncertainty interval. All acquisition fits and labels are part of the recorded training cost.

### 3.5 Competing workflows

Nine competitors are scheduled at every request: the unchanged starting wing, finite-difference direct SLSQP, adjoint-based direct SLSQP, and six frozen surrogate models. Direct SLSQP optimises normalised taper, twist and incidence with a lift equality constraint. Both implementations use the same bounds, scaled objective/constraint functions, a maximum of 60 iterations and objective stopping tolerance 10⁻⁸. The finite-difference step is 10⁻⁴ in normalised coordinates. The adjoint competitor supplies OpenAeroStruct/OpenMDAO total derivatives through exact geometry and fixed-area coefficient conversion [3–5].

Each surrogate searches taper and twist using differential evolution [15], population multiplier 10, at most 80 generations, tolerance 10⁻⁸ and polishing enabled. Invalid incidence predictions or nonpositive/nonfinite outputs receive an infeasible penalty. The predicted candidate is evaluated with the real coarse solver and lift-matched before reference verification. All workflows retain the best available feasible coarse candidate when a search cap is reached. The baseline and proposed candidate can therefore require physical evaluations even when the surrogate prediction itself is cheap.

Lift matching uses bounded warm secant steps with a bracketed fallback. Previous incidence and lift slope are hints, never accepted substitutes for the real lift residual. A trim has at most eight physical evaluations. Each request allows at most 120 forward starts, including verification, and the adjoint competitor additionally allows at most 40 derivative batches. These are equal forward caps with a separate derivative cap, not equal total-work budgets.

### 3.6 Repetition and solver lifecycle

The frozen sequence contains 100 continuous lift requests. Optimiser seeds 11, 23, 37, 51 and 73 each run all requests and all nine competitors in deterministic randomised method order. Numerical execution uses one thread. Competitors retain private exact-value caches, warm designs and lift-slope hints within their own replicate; caches are not shared between competing methods. Direct outcomes do not depend on training data, so they are physically computed once per seed and fully charged in each of the three dataset comparisons.

The bounded-memory implementation releases inactive numerical problem instances while retaining their private mathematical caches. Allocation, rebuilding, release and garbage collection are charged inside the enclosing request. The forward-only path omits unused derivative metadata and evaluates installed velocity-matrix arithmetic in row blocks of at most 64 evaluation points. The adjoint path retains its derivative graph. Interface, value and derivative tests precede the campaign. These lifecycle differences are part of the measured implementation and can affect relative time; the experiment does not establish equivalence to an ideally optimised direct solver.

## 4 Quality decisions and computational accounting

### 4.1 Verified quality and break even

For each request and seed, the numerical comparison reference is the lower verified induced drag returned by the two direct methods at the same mesh. A surrogate meets the quality criterion when

$$ Q = C_Di,ML / min(C_Di,adjoint, C_Di,FD) ≤ 1.002.                      (6) $$

The same designs are assessed again on the audit mesh after fresh lift matching. Fine-grid quality, the paired ratio-change limit and the absolute drag-change limit remain separate gates. Every required request in a workload must pass; failed or budget-limited outcomes are retained. A passing direct reference is not a certificate of global optimality, and the 0.2% tolerance is a declared computational criterion rather than an independently validated engineering requirement.

Actual workload prefixes are N ∈ {1, 5, 10, 25, 50, 100}. A family qualifies only when all 15 optimiser-seed/training-dataset comparisons satisfy the required quality, numerical, validation and timing conditions and beat both direct alternatives. Break-even is the smallest qualifying tested prefix. No interpolated threshold between 25 and 50 is estimated, and an average timing advantage cannot override an individual gate failure.

### 4.2 Cost boundaries

For model j and optimiser seed s, the recorded workload total is

$$ T_ML,j,s(N) = T_common + T_labels,j + T_selection,j + T_load,j,s + Σᵢ₌₁ᴺ T_online,j,s,i.   (7) $$

The corresponding direct total is T_common plus its summed online times. Label generation includes training, validation and test labels and their lift-matching work; targeted acquisition and fitting/selection are included in the recorded upfront bill. Training cost is charged in full in every standalone model/seed comparison. It is not divided by the number of optimiser seeds. Physically reusing a dataset across comparisons does not make its economic allocation disappear.

The common resolution screen is added equally to all workflows. Supplemental audits, development probes, stopped campaigns and discarded timing blocks are separately reported research effort. Final holdout scoring, model-freeze operations and bookkeeping outside the recorded timers are excluded from workload totals. These boundaries make the totals reproducible, but they are not a complete measure of project labour, energy or all end-to-end research time.

Physical operation counts remain typed. In this accounting vocabulary, a physical start means an actually executed numerical operation, not a physical experiment. One derivative batch contains separately counted adjoint right-hand-side starts; these are not added to forward starts as interchangeable calls. Immutable start records are flushed and synchronised before numerical execution, with separate durable outcome records. A fatal process exit can lose a value but cannot erase its reserved cost. Interrupted timing blocks are archived and replayed under the same frozen schedule; their discarded work remains in supplemental accounting.

### 4.3 Paired analysis and manuscript audit

The stored paired analysis uses 10,000 crossed bootstrap draws, random seed 104729, resampling optimiser seeds and training datasets separately [18]. Shared direct outcomes stay paired by seed. Reported statistics are arithmetic means of paired cost ratios, rather than ratios of pooled totals. With only five seed levels and three dataset levels, percentile intervals are exploratory stability summaries, not significance tests, aerodynamic uncertainty bounds or evidence from 15 independent physical experiments. Workload prefixes are nested and dependent.

During manuscript preparation, a read-only reanalysis checked 193 frozen primary source/preserved-artifact hashes and 225 pilot artifact hashes; every check matched. It confirmed 4,500 unique primary records, the request targets, forward/derivative caps and verified lift residuals, and reproduced the family break-even decision from the 270 stored summaries. It did not rerun solvers or independently reconstruct every underlying journal interval. Figures in this paper are newly plotted from the existing machine-readable records; no new aerodynamic experiment was performed for the manuscript.

## 5 Results

### 5.1 Reference resolution and predictive errors

The 40 × 24 to 48 × 32 reference screen passes. Its maximum paired drag-ratio change is 0.04715 percentage points and its maximum absolute relative drag change is 0.2564%. Both are below the specified 0.05-percentage-point and 0.5% limits, but the ratio margin is small. The screen costs 2,093 forward starts and 3,057.8 s, including one recorded backend import charge. These values support the selected assessment resolution for the sampled conditions without proving asymptotic mesh convergence.

Table 1. Predictive errors and label-generation attempts. Drag errors are percentages; incidence RMSE is in degrees. All models pass validation.

| Model | Forward starts | Validation drag RMSE % | Test drag RMSE % | Test max drag error % | Test incidence RMSE ° |
|---|---|---|---|---|---|
| uniform-81021 | 466 | 0.0949 | 0.0994 | 0.2739 | 0.000733 |
| targeted-81021 | 449 | 0.1254 | 0.1198 | 0.3640 | 0.001190 |
| uniform-81022 | 467 | 0.0927 | 0.1545 | 0.4885 | 0.001504 |
| targeted-81022 | 455 | 0.0997 | 0.1706 | 0.4792 | 0.000924 |
| uniform-81023 | 461 | 0.0803 | 0.0911 | 0.2470 | 0.001555 |
| targeted-81023 | 449 | 0.0997 | 0.0950 | 0.2102 | 0.001022 |

All six models select degree three and pass the validation gate. Test relative drag RMSE ranges from approximately 0.091% to 0.171%, with maximum test relative errors from approximately 0.210% to 0.489%. Targeted sampling does not uniformly improve heldout average drag error. This matters because the later difference in qualifying workload results cannot be described simply as a universal regression-accuracy advantage of targeted acquisition.

### 5.2 Full workload cost and time qualification

Table 2. Full 100-request workload ranges. Surrogate times/counts include allocated training and loading. The equal common resolution charge is excluded here; quality counts refer to the 40 × 24 reference.

| Workflow | Recorded time s | Forward starts | Derivative batches | Quality passes | Qualifying time wins |
|---|---|---|---|---|---|
| Unchanged wing | 205.9–256.3 | 178 | 0 | 0/100 | 0/5 |
| Adjoint direct | 1,092.0–1,269.1 | 1,177–1,300 | 350–388 | 100/100 | 0/5 |
| Finite-difference direct | 581.2–941.1 | 2,284–5,555 | 0 | 100/100 | 0/5 |
| Uniform models | 389.4–473.6 | 1,300–1,324 | 0 | 100/100 | 5/15 |
| Targeted models | 389.7–475.6 | 1,287–1,310 | 0 | 100/100 | 15/15 |

At 100 requests, all surrogate and direct competitors return reference-quality designs for all requests. The unchanged wing meets lift feasibility but passes none of the 100 optimisation-quality comparisons in any seed. It is therefore a useful cheap feasible control, but it is not an adequate substitute under this study's tight drag criterion.

Both surrogate families have lower recorded elapsed time than both direct alternatives at the full workload before the common resolution charge. Nevertheless, their qualifying outcomes differ: targeted models pass 15/15 comparisons, while uniform models qualify in only 5/15. The nonqualifying uniform comparisons remain in the analysis despite their favourable times.

![Figure 1](figures/figure_1_workload_cost.png)

Figure 1. Measured workload costs, including each model's full training/selection/loading bill and online work. Lines show medians and shading the full observed range: five optimiser seeds for direct methods, and five seeds crossed with three datasets for each surrogate family. The equal 3,057.8 s common resolution charge is omitted from the plotted ordinate and included in stored full totals. Connecting lines aid reading; they do not estimate untested break-even points. Timing alone does not determine qualification.

The targeted family first qualifies at N = 50; none of N = 1, 5, 10 or 25 satisfies every requirement across all 15 comparisons. Uniform training has no qualifying tested prefix. This is an empirical decision on a discrete set of workloads, not an exact estimate of the minimum number of requests needed in a different sequence, implementation or machine.

### 5.3 Paired cost ratios and the common setup charge

Table 3. Paired mean time ratios at 100 requests. Brackets give exploratory 95% crossed-bootstrap percentile intervals. Qualifying wins include all required gates.

| Family | Comparator | Without common setup | With common setup | Qualifying wins |
|---|---|---|---|---|
| Uniform | Adjoint | 0.3609 [0.3570, 0.3664] | 0.8222 [0.8155, 0.8288] | 5/15 |
| Uniform | Finite difference | 0.5463 [0.4776, 0.6794] | 0.9023 [0.8820, 0.9366] | 5/15 |
| Targeted | Adjoint | 0.3620 [0.3586, 0.3673] | 0.8225 [0.8159, 0.8290] | 15/15 |
| Targeted | Finite difference | 0.5479 [0.4791, 0.6813] | 0.9027 [0.8824, 0.9370] | 15/15 |

At 100 requests, the targeted family's mean paired elapsed-time ratio to finite-difference direct search is 0.5479 without the common resolution charge and 0.9027 with it. The corresponding descriptive reductions are about 45.2% and 9.7%. These are reductions in the declared comparison totals, not in total project effort. The common charge leaves the sign of each within-pair time difference unchanged but compresses percentage savings substantially.

![Figure 2](figures/figure_2_paired_time.png)

Figure 2. Mean paired elapsed-time ratios at 100 requests, with exploratory 95% crossed-bootstrap percentile intervals. Values below one favour the surrogate. The left panel excludes the equal common resolution cost; the right includes it. Shared direct outcomes remain paired by optimiser seed. Intervals describe recorded cost statistics with limited seed/dataset support; they neither grant numerical qualification nor quantify physical aerodynamic uncertainty.

The adjoint-based direct workflow is slower than finite-difference direct search in this low-dimensional implementation despite requiring fewer forward starts. This observation is implementation-specific. It does not contradict the importance of adjoint derivatives in large design spaces [2,5], and it does not show that finite differences are generally preferable. Requiring a qualifying surrogate to beat both alternatives prevents the comparison from relying only on the slower direct implementation.

### 5.4 Mesh sensitivity changes the family conclusion

All six models pass the 0.2% finest-mesh quality criterion for every one of the 100 audited requests. However, uniform-81021 and uniform-81023 exceed the separate paired-ratio sensitivity limit, reaching 0.05054 and 0.05119 percentage points. The largest corresponding values for the targeted models remain below 0.05. Thus small numerical changes can alter a strict all-comparisons qualification decision even when the finest-mesh quality criterion itself passes.

![Figure 3](figures/figure_3_mesh_gate.png)

Figure 3. Maximum absolute paired drag-ratio change between the reference and audit meshes for each model, over all 100 first-seed requests. The dashed line marks the predeclared 0.05-percentage-point limit. Two uniform models narrowly fail this gate. The plot reports a sensitivity decision, not a confidence interval or a certified discretisation-error bound.

The audit costs 2,218 forward starts and 3,583.3 s, separately from online workload totals. Because it covers only the first optimiser seed, “all 15 comparisons qualify” must always be read together with this shared audit scope. Repeating the larger-mesh audit for the other four seeds is a necessary extension before claiming equally strong resolution evidence for every replicate.

### 5.5 Forward evaluations and total research effort

At 100 requests, uniform models use fewer forward starts than both direct alternatives in 0/15 comparisons; targeted models do so in 2/15. No tested prefix provides family-wide forward savings against both directs. Adjoint batches and their nested linear solves cannot be converted into equivalent forward calls by simply adding counts. Elapsed time includes their work and remains the primary efficiency measure.

Canonical campaign journals record 63,852 forward starts, 1,899 derivative batches and 3,798 nested adjoint right-hand-side starts, with no failed or unfinished canonical operation. There are no failed request records; 110 searches are budget-limited and retained. Including documented stopped campaigns, matcher experiments, controls and discarded timing work gives 88,626 forward starts, 2,634 derivative batches and 5,266 adjoint right-hand-side starts. These broader counts are disjoint-accounting research totals, not the bill for a single deployable surrogate.

Two earlier campaigns stopped with unconfirmed exit causes. Their unfinished starts remain charged and provide neither labels nor invented durations. A later interrupted seed-51 timing block was archived and replaced using the same settings, models and schedule. The archived block contains 5,587 forward starts, 200 derivative-batch starts and 398 adjoint right-hand-side starts, including one unfinished derivative batch. Canonical timing checks pass after recovery; the discarded work is preserved outside those timings.

### 5.6 Fresh request pilot

A separate bounded pilot uses 12 previously unused continuous lift requirements, sampled one per equal-width stratum in 0.4–0.6 with request seed 104743. Targets are more than 10⁻⁸ from every parent request and from training lift levels. Optimiser seed 101 differs from the five primary seeds. The unchanged six models are reused without fitting. Nine methods yield 108 primary records, followed by a complete 48 × 32 audit. All phases share a 4,000-forward-start cap.

Table 4. Twelve fresh-request costs. Allocated totals include the complete parent training bill and new loading; training was not physically repeated. The supplemental audit is separate.

| Workflow | New online time s | Full allocated time s | New online forwards | Full allocated forwards |
|---|---|---|---|---|
| Adjoint direct | 138.98 | 138.98 | 164 | 164 |
| Finite-difference direct | 76.99 | 76.99 | 505 | 505 |
| Uniform 81021 | 39.22 | 90.99 | 100 | 566 |
| Targeted 81021 | 37.91 | 88.19 | 98 | 547 |
| Uniform 81022 | 38.83 | 90.40 | 100 | 567 |
| Targeted 81022 | 39.14 | 90.34 | 100 | 555 |
| Uniform 81023 | 39.99 | 90.51 | 102 | 563 |
| Targeted 81023 | 40.24 | 91.41 | 102 | 551 |

All six models and both direct alternatives pass 12/12 primary quality, fine-mesh quality, mesh-sensitivity and lift checks. The baseline again passes 0/12 optimisation-quality checks. The surrogate online stages take 37.91–40.24 s, but full allocated training/loading/online costs are 88.19–91.41 s, above the 76.99 s finite-difference direct result. Thus the pilot supports quality transfer to these fresh requirements without demonstrating a standalone 12-request timing advantage.

![Figure 4](figures/figure_4_fresh_requests.png)

Figure 4. Fresh-request pilot time, separating new online work from allocated parent training and new loading. The vertical dotted line is the finite-difference direct time. The parent models were physically reused; allocating their complete training bill is an economic comparison, not a claim that training was repeated in the pilot. Common historical resolution work and the new supplemental audit are outside these plotted per-method totals.

Actual new pilot work is 1,557 forward starts, 53 derivative batches and 106 nested adjoint right-hand-side starts. Of the forward work, 1,294 starts are primary online evaluations and 263 are supplemental audit work. The audit takes 422.99 s; the managed process takes 903.07 s overall across all competitors and reporting. These quantities are not substituted for one method's online time. The pilot has one optimiser seed and a short workload, so it does not replace the parent break-even experiment or erase the original uniform-model mesh-gate failures.

## 6 Discussion

### 6.1 What the timing benefit establishes

The main result is that the recorded targeted workflow repays its declared upfront cost by the tested 50-request prefix while meeting the study's quality and sensitivity conditions. This supports reuse as an economic mechanism: expensive preparation can be justified when enough related requests follow. It does not imply that a single prediction, a single optimised wing or a previously inspected ten-request study already demonstrates the same benefit.

The fresh-request pilot provides a useful counterpoint. Its online surrogate stage is substantially faster than direct optimisation, yet a complete standalone allocation makes the short workload slower than finite-difference direct search. A marginal-use decision for an already purchased model could instead exclude sunk training cost, but that is a different decision boundary. Both views are meaningful if named explicitly; presenting marginal inference time as an all-in speedup would obscure the distinction.

The measured threshold includes private warm starts and caches within repeated sequences. These features are legitimate parts of the configured workload and are available to direct competitors too. They also make request order important. A shuffled distribution of lift requirements, a different range, an altered baseline or a requirement for cold-start execution could change the outcome. The current results should therefore guide the design of another benchmark rather than serve as a fixed deployment rule.

### 6.2 Targeted sampling and competing explanations

Targeted training qualifies where uniform training does not, but its heldout regression errors are not consistently lower. The decisive difference arises from the combination of optimisation outcomes and a narrow mesh-sensitivity gate. This is compatible with the general motivation for sampling near decision-relevant parts of the response surface [1,8], but it is not proof that the acquisition heuristic is intrinsically superior.

Only three fresh training seeds are available. Uniform labels were generated before targeted labels within each dataset, and differing trim counts, setup states and execution order can influence elapsed cost. The fine-grid audit covers one optimiser seed. Two uniform failures lie just above the declared ratio limit, so the family conclusion is sensitive to the chosen, prospectively fixed numerical decision. Reporting those facts is more informative than either relaxing the gate or claiming a broad targeted-learning accuracy advantage.

### 6.3 Why stronger direct baselines matter

The project's initial comparison suggested a benefit against a nested lift-trim direct formulation. Subsequent direct reparameterisation made incidence an explicit constrained variable and substantially changed the comparison. The latest campaign includes that stronger finite-difference formulation and an adjoint-based alternative. Its lesson is methodological: an ML workflow should be compared against an efficiently formulated direct method with comparable bounds, quality checks and reuse opportunities.

Still stronger competitors remain possible. Analytic or reduced-order lift matching, tuned SLSQP scaling, alternative local solvers, a direct fine-grid polish, derivative-informed surrogates [10,11] and discrepancy-aware multi-fidelity learning [12] have not been tested. Since taper and twist form a very small design space, a dense reusable response table or interpolation scheme is another credible baseline. The present experiment does not establish superiority over every practical low-dimensional strategy.

### 6.4 Connection to the broader project

The preserved 2D workflow contains 59,655 requested points, of which 58,059 converge. Its installed expanded predictor uses separately selected gradient-boosting models for lift, drag and pitching moment, with geometry-heldout test RMSE of approximately 0.01295, 0.000705 and 0.00310. These values measure emulation of XFOIL [21], whose viscous/inviscid formulation differs from the wing VLM. Its training costs and aerodynamic gains are not combined with the repeated-wing benchmark.

The separate broad-wing surrogate was built from 9,100 real VLM evaluations, with 5,880 training, 1,260 validation, 1,260 test and 700 independent rows. Its selected physics-scaled degree-three ridge model gives independent RMSE of approximately 0.001879 in lift, 0.0001394 in induced drag and 0.002958 in inviscid pitching moment. It demonstrates the wider software pipeline, but it is not one of the six narrow prescribed-lift models. Keeping these models separate prevents a broad app demonstration from being mistaken for the evidence behind the 50-request finding.

## 7 Limitations and requirements for a stronger claim

The principal limitation is aerodynamic model validity. An incompressible isolated rigid-wing VLM cannot resolve viscous profile drag, separation, stall, compressibility, aeroelasticity or complete-aircraft trim. Cross-mesh agreement and earlier AeroSandbox consistency checks concern numerical implementations with related assumptions. No wind-tunnel or independent higher-fidelity validation establishes the physical performance of the selected designs [20].

The numerical assessment is also limited. Two selected resolutions and empirical tolerances do not demonstrate asymptotic convergence [19]. Optimisation occurs on a coarser mesh than verification; the resulting designs are assessed on the finer mesh, not proved optimal there. The direct reference is the better of two obtained local-search outcomes, not a known global minimum. Larger-mesh auditing covers only one of five optimiser seeds.

Statistical and timing support is modest. Three datasets and five optimiser seeds do not constitute 15 independent physics experiments. Direct outcomes are shared, prefixes are nested and all requests remain within one narrow lift range. The bootstrap intervals are descriptive. One local software/runtime configuration underlies elapsed times; the frozen records specify package versions but do not provide a complete hardware, energy, utilisation and thermal-control benchmark. Timings include the stated lifecycle costs but exclude some end-to-end bookkeeping and project effort. No cross-machine timing claim is supported.

Further work should prospectively freeze new request sequences and extend the fine-grid audit to all seeds; repeat timing on documented hardware and separated execution sessions; include cold-start and warm-start alternatives; compare interpolation, stronger direct solvers and derivative-informed surrogates; and test whether the result survives profile-drag and higher-fidelity physics. Label, derivative, audit and failed-attempt costs should remain separately visible. Any threshold revision requires a new declared experiment rather than reinterpretation of the current frozen pass/fail rules.

## 8 Conclusions

The completed study supports a conditional elapsed-time advantage for targeted polynomial surrogates in repeated prescribed-lift optimisation of a fixed-span, fixed-area NACA 2412 wing. The first qualifying tested workload is 50 requests across all 15 seed/dataset comparisons under the declared quality and mesh-sensitivity policy. Uniform surrogates qualify at none of the tested prefixes because two models narrowly fail the paired mesh-sensitivity gate. These decisions remain distinct from low prediction error and favourable average time.

The benefit is not a robust reduction in forward solver evaluations: at 100 requests only 2/15 targeted comparisons use fewer forward starts than both direct alternatives. The independent 12-request pilot retains acceptable numerical quality but does not repay full allocated training cost. Training allocation, strong direct formulations and numerical assessment therefore determine what can be claimed about ML efficiency. The evidence establishes neither physical aerodynamic accuracy nor global or general ML superiority.

## Data and code availability

The study is supported by the local Ml Aero project. The primary records are under `3D Wing Lab/results/focused-wing-resolved-serial/`, with frozen methods under `research/focused_wing/resolved_serial/`. The paired analysis is under `results/focused-wing-paired-analysis/`; the new-request pilot is under `results/focused-wing-request-pilot/`. These local files are not assigned a public archival DOI in this manuscript. Public release, licensing and repository access require author review.

The manuscript supplement contains the read-only evidence extraction script, source hashes, derived workload tables, the manuscript source, a literature access register and scripts for its new figures. Full raw solver journals and trained models remain in the original project and are not duplicated in the supplement. Package versions frozen by the primary experiment are Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, OpenAeroStruct 2.12.0, OpenMDAO 3.45.1, joblib 1.6.0, threadpoolctl 3.7.0 and Matplotlib 3.11.2. The primary protocol, result summaries, audit limitations and interrupted-work accounting must accompany any reproduction.

## Authorship and disclosure

This is a draft prepared from existing project evidence; it does not report newly executed aerodynamic experiments. Author names, affiliations, contributions, funding and competing-interest declarations have not been supplied and must be completed by the responsible human authors before submission. AI assistance was used for literature discovery, drafting, source checking, descriptive reanalysis and figure/document preparation. Human authors remain responsible for verification, attribution, disclosure under the chosen venue's policy and approval of the manuscript. No journal acceptance, peer review or novelty priority is implied.

## References

[1] Jones, D. R., Schonlau, M., and Welch, W. J. (1998). Efficient Global Optimization of Expensive Black-Box Functions. Journal of Global Optimization, 13, 455–492. https://doi.org/10.1023/A:1008306431147

[2] Jameson, A. (1988). Aerodynamic design via control theory. Journal of Scientific Computing, 3, 233–260. https://doi.org/10.1007/BF01061285

[3] Jasa, J. P., Hwang, J. T., and Martins, J. R. R. A. (2018). Open-source coupled aerostructural optimization using Python. Structural and Multidisciplinary Optimization, 57, 1815–1827. https://doi.org/10.1007/s00158-018-1912-8

[4] Gray, J. S., Hwang, J. T., Martins, J. R. R. A., Moore, K. T., and Naylor, B. A. (2019). OpenMDAO: An open-source framework for multidisciplinary design, analysis, and optimization. Structural and Multidisciplinary Optimization, 59, 1075–1104. https://doi.org/10.1007/s00158-019-02211-z

[5] Martins, J. R. R. A., and Hwang, J. T. (2013). Review and Unification of Methods for Computing Derivatives of Multidisciplinary Computational Models. AIAA Journal, 51, 2582–2599. https://doi.org/10.2514/1.J052184

[6] Liem, R. P., Mader, C. A., and Martins, J. R. R. A. (2015). Surrogate Models and Mixtures of Experts in Aerodynamic Performance Prediction for Aircraft Mission Analysis. Aerospace Science and Technology, 43, 126–151. https://doi.org/10.1016/j.ast.2015.02.019

[7] Hasan, M., Redonnet, S., and Zhongmin, D. (2025). Aerodynamic optimization of aircraft wings using machine learning. Advances in Engineering Software, 200, 103801. https://doi.org/10.1016/j.advengsoft.2024.103801

[8] Diaw, A., McKerns, M., Sagert, I., Stanton, L. G., and Murillo, M. S. (2024). Efficient learning of accurate surrogates for simulations of complex systems. Nature Machine Intelligence, 6, 568–577. https://doi.org/10.1038/s42256-024-00839-1

[9] Zhang, Y., and Han, Z.-H. (2026). Enhancing surrogate-based aerodynamic shape optimization via dataset-independent generative modelling and dimensionality reduction. Engineering Applications of Computational Fluid Mechanics, article 2629111. https://doi.org/10.1080/19942060.2026.2629111

[10] Bouhlel, M. A., and Martins, J. R. R. A. (2019). Gradient-enhanced kriging for high-dimensional problems. Engineering with Computers, 35, 157–173. https://doi.org/10.1007/s00366-018-0590-x

[11] Bouhlel, M. A., Hwang, J. T., Bartoli, N., Lafage, R., Morlier, J., and Martins, J. R. R. A. (2019). A Python surrogate modeling framework with derivatives. Advances in Engineering Software, 135, 102662. https://doi.org/10.1016/j.advengsoft.2019.03.005

[12] Forrester, A. I. J., Sóbester, A., and Keane, A. J. (2007). Multi-fidelity optimization via surrogate modelling. Proceedings of the Royal Society A, 463, 3251–3269. https://doi.org/10.1098/rspa.2007.1900

[13] McKay, M. D., Beckman, R. J., and Conover, W. J. (1979). A Comparison of Three Methods for Selecting Values of Input Variables in the Analysis of Output from a Computer Code. Technometrics, 21, 239–245. https://doi.org/10.1080/00401706.1979.10489755

[14] Hoerl, A. E., and Kennard, R. W. (1970). Ridge Regression: Biased Estimation for Nonorthogonal Problems. Technometrics, 12, 55–67. https://doi.org/10.1080/00401706.1970.10488634

[15] Storn, R., and Price, K. (1997). Differential Evolution – A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces. Journal of Global Optimization, 11, 341–359. https://doi.org/10.1023/A:1008202821328

[16] SciPy developers (2026). minimize method SLSQP. SciPy official reference documentation, accessed 23 November 2026. https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html

[17] Cawley, G. C., and Talbot, N. L. C. (2010). On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. Journal of Machine Learning Research, 11, 2079–2107. https://www.jmlr.org/papers/v11/cawley10a.html

[18] Owen, A. B. (2007). The pigeonhole bootstrap. Annals of Applied Statistics, 1, 386–411. https://doi.org/10.1214/07-AOAS122

[19] Celik, I. B., Ghia, U., Roache, P. J., Freitas, C. J., Coleman, H., and Raad, P. E. (2008). Procedure for Estimation and Reporting of Uncertainty Due to Discretization in CFD Applications. Journal of Fluids Engineering, 130, 078001. https://doi.org/10.1115/1.2960953

[20] Oberkampf, W. L., and Trucano, T. G. (2002). Verification and validation in computational fluid dynamics. Progress in Aerospace Sciences, 38, 209–272. https://doi.org/10.1016/S0376-0421(02)00005-2

[21] Drela, M. (1989). XFOIL: An Analysis and Design System for Low Reynolds Number Airfoils. In T. J. Mueller (ed.), Low Reynolds Number Aerodynamics, Lecture Notes in Engineering 54, Springer, pp. 1–12. https://doi.org/10.1007/978-3-642-84010-4_1

[22] Geurts, P., Ernst, D., and Wehenkel, L. (2006). Extremely randomized trees. Machine Learning, 63, 3–42. https://doi.org/10.1007/s10994-006-6226-1

[23] Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. Annals of Statistics, 29, 1189–1232. https://doi.org/10.1214/aos/1013203451

[24] Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830. https://www.jmlr.org/papers/v12/pedregosa11a.html

[25] Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. Nature Methods, 17, 261–272. https://doi.org/10.1038/s41592-019-0686-2

## Appendix A Evidence used in the manuscript

| Record within 3D Wing Lab | Role in this paper |
|---|---|
| research/focused_wing/resolved_serial/protocol.md | Frozen design, numerical gates and accounting scope |
| results/focused-wing-resolved-serial/manifest.json | Requests, schedule, runtime and frozen source hashes |
| results/focused-wing-resolved-serial/benchmark.json | 4,500 primary method/request records |
| results/focused-wing-resolved-serial/workload-summary.json | 270 prefixes and qualification decisions |
| results/focused-wing-resolved-serial/resolution.json and audit.json | Reference selection and first-seed larger-mesh assessment |
| results/focused-wing-resolved-serial/accounting.json and verification.json | Typed effort, interruption history and campaign integrity checks |
| results/focused-wing-paired-analysis/analysis.json | Paired ratios and crossed-bootstrap summaries |
| results/focused-wing-request-pilot/verification.json | Fresh-request quality, timing and physical work |

The main empirical findings come from these project records, not from external literature. Later completed campaign evidence takes precedence over historical README and Word-guide status statements. The manuscript audit verifies selected frozen bytes and summary-level numerical consistency; stored comprehensive journal-verification reports are identified as existing campaign evidence. No new test of physical accuracy or independent rerun of every numerical operation is claimed.
