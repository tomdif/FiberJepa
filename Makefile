PYTHON ?= python

.PHONY: help check lint test demo evidence release-check
help:
	@echo "make check          Run offline checks and unit tests"
	@echo "make demo           Fit two paths on CPU"
	@echo "make release-check  Include checkpoint tests and build the package"

check: lint evidence test

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

test:
	$(PYTHON) -m pytest -q

demo:
	$(PYTHON) -m fiberjepa demo

evidence:
	$(PYTHON) tools/jepa_index.py --check
	$(PYTHON) tools/jepa_queries.py
	$(PYTHON) tools/jepa_readmes.py
	$(PYTHON) tools/check_pro.py
	$(PYTHON) tools/check_ablations.py
	$(PYTHON) tools/check_standard.py
	$(PYTHON) -m experiments.performance.catalog
	$(PYTHON) -m experiments.multimodal.catalog
	$(PYTHON) -m experiments.multimodal.latency_report
	$(PYTHON) -m experiments.multimodal.search_report
	$(PYTHON) -m experiments.multimodal.rolling_report
	$(PYTHON) -m experiments.multimodal.gallery_memory
	$(PYTHON) -m experiments.multimodal.gallery_parallel
	@for host in cpu a100 rtx; do $(PYTHON) -m experiments.multimodal.chunked_check --verify --host $$host || exit 1; done
	$(PYTHON) -m experiments.shared.pilot
	$(PYTHON) -m experiments.shared.series
	$(PYTHON) -m experiments.shared.published
	$(PYTHON) -m experiments.shared.peer_size
	$(PYTHON) -m experiments.shared.cadence
	$(PYTHON) -m experiments.shared.families --offline
	$(PYTHON) -m experiments.shared.discovery
	$(PYTHON) -m experiments.shared.sampling --offline
	$(PYTHON) -m experiments.shared.familiar
	$(PYTHON) -m experiments.shared.familiar --repeats
	$(PYTHON) -m experiments.shared.horizon_report
	$(PYTHON) -m experiments.shared.exposure --results
	$(PYTHON) -m experiments.shared.confirm_report
	$(PYTHON) -m experiments.shared.prefix_audit
	$(PYTHON) -m experiments.shared.paired_frames_report
	$(PYTHON) -m experiments.shared.short_unified_report
	$(PYTHON) -m experiments.shared.short_direct_report
	$(PYTHON) -m experiments.shared.challenge verify
	$(PYTHON) -m experiments.shared.exploration routes
	$(PYTHON) -m experiments.shared.exploration proposals
	$(PYTHON) -m experiments.shared.exploration retry
	$(PYTHON) -m experiments.shared.retry_audit
	$(PYTHON) -m experiments.shared.one_report
	$(PYTHON) -m experiments.shared.one_effect
	$(PYTHON) -m experiments.shared.transfer_report
	$(PYTHON) -m experiments.shared.public_unified_report
	$(PYTHON) -m experiments.shared.choose_cycle
	$(PYTHON) -m experiments.shared.deadline_report
	$(PYTHON) -m experiments.shared.choose_interval
	$(PYTHON) -m experiments.shared.interval_report
	$(PYTHON) -m experiments.shared.placement_report
	$(PYTHON) -m experiments.shared.spans_report
	$(PYTHON) -m experiments.shared.turn_lock verify
	$(PYTHON) -m experiments.shared.turn_public_report
	$(PYTHON) -m experiments.shared.uncertainty_report
	$(PYTHON) -m experiments.shared.curves report
	$(PYTHON) -m experiments.shared.loop_bench report
	$(PYTHON) -m experiments.shared.secant_bench report
	$(PYTHON) -m experiments.shared.continuation_bench report
	$(PYTHON) -m experiments.shared.rollout_ranking report
	$(PYTHON) -m experiments.shared.rollout_bench report
	$(PYTHON) -m experiments.shared.change_cases verify
	$(PYTHON) -m experiments.shared.response_report
	$(PYTHON) -m experiments.shared.change_lock verify
	$(PYTHON) -m experiments.shared.change_report
	$(PYTHON) -m experiments.shared.combined_lock verify
	$(PYTHON) -m experiments.shared.combined_report
	$(PYTHON) -m experiments.shared.combined_replay_report
	$(PYTHON) -m experiments.shared.combined_replay_report --external
	$(PYTHON) -m experiments.shared.outline_cases audit
	$(PYTHON) -m experiments.shared.outline_retain --offline
	$(PYTHON) -m experiments.shared.outline_pilot verify
	$(PYTHON) -m experiments.shared.silhouette_probe verify
	$(PYTHON) -m experiments.shared.silhouette_cache verify
	$(PYTHON) -m experiments.shared.silhouette_evidence receipt
	$(PYTHON) -m experiments.shared.silhouette_cases audit
	$(PYTHON) -m experiments.shared.silhouette_retain --offline
	$(PYTHON) -m experiments.shared.silhouette_models report
	$(PYTHON) -m experiments.shared.silhouette_lock verify
	$(PYTHON) -m experiments.shared.silhouette_report
	$(PYTHON) -m experiments.shared.reversal_cases verify
	$(PYTHON) -m experiments.shared.adapt_report
	$(PYTHON) -m experiments.shared.v2_fit verify
	$(PYTHON) -m experiments.shared.v2_repeat_report
	$(PYTHON) -m experiments.shared.v2_repeat_report --external
	$(PYTHON) -m experiments.shared.v2_lock outlines verify
	$(PYTHON) -m experiments.shared.v2_report outlines
	$(PYTHON) -m experiments.shared.v2_lock reversal verify
	$(PYTHON) -m experiments.shared.v2_report reversal
	$(PYTHON) -m experiments.shared.candidate_report
	$(PYTHON) -m experiments.shared.rare check
	$(PYTHON) -m experiments.shared.turn_report
	$(PYTHON) -m experiments.shared.turn_report --external
	$(PYTHON) -m experiments.shared.public_limits
	$(PYTHON) -m experiments.shared.pickup_replay verify
	$(PYTHON) -m experiments.shared.turn_repeat_report
	$(PYTHON) -m experiments.shared.contact_report
	$(PYTHON) -m experiments.shared.contact_report sparse
	$(PYTHON) -m experiments.performance.omission_report
	$(PYTHON) -m experiments.performance.sparse verify
	$(PYTHON) -m experiments.transfer.analyze
	$(PYTHON) -m experiments.replication.analyze
	$(PYTHON) -m experiments.decision.analysis
	$(PYTHON) -m experiments.reaching.report
	$(PYTHON) -m experiments.road.report
	$(PYTHON) -m experiments.paarbench.analyze_frozen
	$(PYTHON) -m experiments.orbit.study check
	$(PYTHON) -m experiments.orbit.audit development
	$(PYTHON) -m experiments.orbit.audit test
	$(PYTHON) -m experiments.turns.study verify
	$(PYTHON) -m experiments.turns.audit practice
	$(PYTHON) -m experiments.turns.audit reserve
	$(PYTHON) -m experiments.revisit.run check
	$(PYTHON) -m experiments.revisit.audit
	$(PYTHON) -m experiments.branch.audit
	$(PYTHON) -m experiments.branch.validation
	$(PYTHON) -m experiments.branch.study check
	$(PYTHON) -m experiments.branch.results pilot
	$(PYTHON) -m experiments.branch.results fresh
	$(PYTHON) -m experiments.branch.results public
	$(PYTHON) -m experiments.paarbench.analyze_adapters response
	$(PYTHON) -m experiments.paarbench.analyze_adapters bridge
	$(PYTHON) -m experiments.paarbench.analyze_adapters control
	$(PYTHON) -m experiments.paarbench.analyze_adapters chart
	$(PYTHON) -m experiments.paarbench.switches chart
	$(PYTHON) -m experiments.paarbench.analyze_adapters delta
	$(PYTHON) -m experiments.paarbench.switches delta
	$(PYTHON) -m experiments.paarbench.slope_audit
	$(PYTHON) -m experiments.paarbench.slope_report
	$(PYTHON) -m experiments.paarbench.maze_audit
	$(PYTHON) -m experiments.paarbench.maze_effects
	$(PYTHON) -m experiments.paarbench.frontier response bridge control chart delta transport off slope continued
	$(PYTHON) -m experiments.behavior.records training
	$(PYTHON) -m experiments.behavior.records public
	$(PYTHON) -m experiments.behavior.reach_pairs
	$(PYTHON) -m experiments.droid.analyze
	$(PYTHON) -m experiments.references.analyze droid
	$(PYTHON) -m experiments.references.analyze simulator
	$(PYTHON) -m experiments.references.fourroom
	$(PYTHON) -m experiments.references.recheck
	$(PYTHON) -m experiments.clear.analyze
	$(PYTHON) -m experiments.cube.analyze
	$(PYTHON) -m experiments.contour.pilots.audit
	$(PYTHON) -m experiments.contour.analyze
	$(PYTHON) -m experiments.tempo.analyze
	$(PYTHON) -m experiments.tempo.latency_audit
	$(PYTHON) -m experiments.tempo.latency_audit --backend cuda
	$(PYTHON) -m experiments.tempo.development
	$(PYTHON) -m experiments.tempo.travel
	$(PYTHON) -m experiments.tempo.deadline_errors
	$(PYTHON) -m experiments.tempo.followup
	$(PYTHON) -m experiments.tempo.boundary_report
	$(PYTHON) -m experiments.tempo.beam_report
	$(PYTHON) -m experiments.tempo.pace_report
	$(PYTHON) -m experiments.tempo.extension_report
	$(PYTHON) -m experiments.tempo.clock_report
	$(PYTHON) -m experiments.slip.swap_report
	$(PYTHON) -m experiments.counter.registry
	$(PYTHON) -m experiments.counter.analysis dev
	$(PYTHON) -m experiments.counter.analysis extension
	$(PYTHON) -m experiments.slip.reuse_report
	$(PYTHON) -m experiments.slip.compatible_report
	$(PYTHON) -m experiments.slip.profile
	$(PYTHON) -m experiments.slip.audit
	$(PYTHON) -m experiments.slip.pilot_report
	$(PYTHON) -m experiments.slip.trust_report
	$(PYTHON) -m experiments.slip.surface_report
	$(PYTHON) -m experiments.slip.continuity_report
	$(PYTHON) -m experiments.tempo.extra_report grace
	$(PYTHON) -m experiments.tempo.extra_report brake
	$(PYTHON) -m experiments.tempo.brake_report brake
	$(PYTHON) -m experiments.tempo.extra_report backup
	$(PYTHON) -m experiments.tempo.brake_report backup
	$(PYTHON) -m experiments.tempo.extra_report impact
	$(PYTHON) -m experiments.tempo.tournament_fits
	$(PYTHON) -m experiments.tempo.extra_report rally
	$(PYTHON) -m experiments.tempo.extra_report opening
	$(PYTHON) -m experiments.tempo.opening_audit
	$(PYTHON) -m experiments.tempo.extra_report select
	$(PYTHON) -m experiments.tempo.vision_audit
	$(PYTHON) -m experiments.tempo.extra_report fractional
	$(PYTHON) -m experiments.tempo.extra_report swivel
	$(PYTHON) -m experiments.tempo.target_fits swivel
	$(PYTHON) -m experiments.tempo.extra_report lookahead
	$(PYTHON) -m experiments.tempo.echo
	$(PYTHON) -m experiments.tempo.extra_report knots
	$(PYTHON) -m experiments.tempo.target_fits knots
	$(PYTHON) -m experiments.tempo.rescue_report
	$(PYTHON) -m experiments.tempo.rescue_phases
	$(PYTHON) -m experiments.tempo.reclaim_report
	$(PYTHON) -m experiments.tempo.gap_report
	$(PYTHON) -m experiments.tempo.extra_report diversity
	$(PYTHON) -m experiments.tempo.handover_audit
	$(PYTHON) -m experiments.tempo.extra_report echo
	$(PYTHON) -m experiments.tempo.extra_report goalset
	$(PYTHON) -m experiments.tempo.extra_report secant
	$(PYTHON) -m experiments.tempo.extra_report rail
	$(PYTHON) -m experiments.tempo.corner_report --pilot
	$(PYTHON) -m experiments.tempo.corner_report
	$(PYTHON) -m experiments.tempo.corner_forks slide pry
	$(PYTHON) -m experiments.tempo_pro.analyze
	$(PYTHON) tools/check_inventory.py
	$(PYTHON) tools/check_docs.py

release-check: check
	$(PYTHON) tools/check_pro.py --weights
	$(PYTHON) examples/pusht_pro.py
	$(PYTHON) -m build
