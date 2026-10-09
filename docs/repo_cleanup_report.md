# Repository cleanup report

Date: 2026-10-05. Reviewed commit: `de98d2f`. Changes are uncommitted in the working tree.

Scope: maintenance only. No intentional behaviour changes, no new features, no retraining, no navigation, SLAM, LiDAR, motor, or safety logic changed, no hardware behaviour guessed. Historical experiment outputs, datasets, and report evidence were kept.

> **SUPERSEDED DESIGN DECISION (addendum, 2026-10-09).** At the time of this report, schema
> 2.0's action was motor torque (`left_motor_torque_nm`/`right_motor_torque_nm`), and several
> items below (the HARDWARE/SAFETY TODO table, the torque-mapping blocker, the EDA docstring
> description) describe that design. The rover builder subsequently clarified that the
> motor-control software works in wheel velocity, not torque, and the motor-driver node owns
> the velocity -> turns/second -> ODrive conversion. Schema 2.0 was redefined to
> `[left_wheel_velocity_mps, right_wheel_velocity_mps]` in m/s. No real torque dataset was ever
> collected under the design described below, so nothing here was invalidated data -- only the
> target interface changed. This report is left as a point-in-time record rather than rewritten;
> see `docs/vla.md` and `docs/teleop_collection.md` for the current schema 2.0 definition.

## 1. Files deleted

| File | Reason |
|---|---|
| `.DS_Store` (8 tracked files: repo root, `configs/`, `docs/`, `scripts/`, `src/`, `src/navigation/`, `tests/`, `tests/navigation/`) | macOS Finder metadata, not source. `.DS_Store` is now in `.gitignore`. |

Deleted in the earlier simulator-removal pass (listed here for completeness): `src/vla/sim/` (toy simulator), `src/vla/converters/simulation.py`, `scripts/generate_vla_demonstrations.py`, `scripts/convert_simulation_vla.py`, `tests/vla/test_toy_rover_sim.py`, `tests/vla/test_simulation_converter.py`, `tests/vla/test_demonstration_pipeline.py`. Their only purpose was the simulator, which is no longer an active data source.

## 2. Files renamed

None.

## 3. Files modified

Source: `src/analysis/vla_eda.py`, `src/data/manifest.py`, `src/data/registry.py`, `src/evaluation/grounding_metrics.py`, `src/grounding/candidate_filter.py`, `src/grounding/evaluate.py`, `src/grounding/expression_parser.py`, `src/grounding/spatial_reranker.py`, `src/grounding/spatial_reranker_v2.py`, `src/grounding/visualization.py`, `src/tracking/base_tracker.py`, `src/tracking/metrics.py`, `src/vla/converters/teleop.py`, `src/vla/evaluation.py`, `src/vla/teleop/config.py`, `src/vla/teleop/schemas.py`, `src/vla/teleop/session.py`, `src/vla/teleop/sources.py`, `src/vla/teleop/terminal.py`, `src/vla/training.py`, `src/vla/validation.py`.

Scripts: `scripts/build_vla_dataset.py`, `scripts/demo_navigation.py` (label only), `scripts/evaluate_rover_vla.py` (label and docstring), `scripts/run_lesson6_eda.py` (stale message), `scripts/train_rover_vla.py` (label and docstring), `scripts/validate_vla_dataset.py`.

Config: `configs/teleop_collection.yaml` (status labels on every field; values unchanged), `configs/vla.yaml` (safety TODO), `.gitignore` (`.DS_Store`).

Docs: `README.md` (new "Current project state" and "Current commands" sections; duplicated command blocks replaced with pointers), `docs/vla.md` (schema wording, removal notes), `docs/teleop_collection.md` (earlier schema 2.0 update).

Tests: `tests/analysis/test_common.py`, `tests/test_live_grounding.py`, `tests/test_target_manager.py`, `tests/vla/test_config.py`, `tests/vla/test_episode.py`, `tests/vla/test_lerobot_writer.py`, `tests/vla/test_validation.py` (unused imports), `tests/vla/test_training_integration.py` (builds its dataset from the synthetic fixture, not the removed generator), `tests/vla/teleop/test_hardware_webcam.py` (TODO), plus schema 2.0 and mixed-schema tests added earlier.

## 4. Dead code removed

- `src/data/manifest.py`: `write_manifest`, `read_manifest`, `read_metadata`, `_to_jsonable` (no references anywhere). Kept `write_metadata`, which two scripts use.
- `src/data/registry.py`: `set_dataset_field`, `save_registry` (no references after the above).
- `src/grounding/expression_parser.py`: `parse_expression_full` and the `ParsedExpression` dataclass it alone constructed.
- `src/vla/teleop/schemas.py`: `SessionRecord` (no references).
- 15 unused imports across `src/`, `scripts/`, and `tests/`, including `iou_xyxy` in `src/grounding/evaluate.py` and the `BoxXYXY` import in `spatial_reranker_v2.py`.

## 5. Duplicate code removed

- `BoxXYXY = tuple[float, float, float, float]` was defined in seven modules. The canonical definition is now `src/data/boxes.py`, and all seven import it.
- `_bounds_from_config` was copied in `scripts/build_vla_dataset.py` and `scripts/validate_vla_dataset.py`. It is now `vla.validation.action_bounds_from_config(config)`.

Left alone on purpose: small private helpers with the same names in different modules (`_read_csv` x2, `_load_csv` x4, `_percentile` x3, `_to_float` x2). They differ in null and error handling, so merging them is a behaviour decision, not a cleanup.

## 6. TODOs standardized

No `TODO`, `FIXME`, or `HACK` markers existed in the code before this pass. The matches for "later" and "temporary" are prose or test names, such as `test_temporary_loss_is_allowed`, and were left unchanged.

Ten labelled TODOs were added where real work is missing. Each says what is missing, why it is blocked, and what unblocks it:

| Category | Count | Locations |
|---|---:|---|
| TODO(HARDWARE) | 2 | `src/vla/teleop/sources.py` (placeholders), `src/vla/converters/teleop.py` (torque mapping) |
| TODO(SAFETY) | 3 | `src/vla/teleop/terminal.py` (X key), `src/vla/teleop/config.py` (estop), `configs/vla.yaml` (torque bounds) |
| TODO(VLA) | 2 | `scripts/train_rover_vla.py`, `scripts/evaluate_rover_vla.py` (schema 2.0 support) |
| TODO(EVAL) | 1 | `src/vla/evaluation.py` (closed-loop rollout) |
| TODO(NAV-OWNED) | 1 | `scripts/demo_navigation.py` (imports modules that do not exist) |
| TODO(TEST) | 1 | `tests/vla/teleop/test_hardware_webcam.py` (CSI camera test) |
| TODO(DATA) | 0 | none |
| TODO(DOCS) | 0 | none |

## 7. Stale documentation corrected

- `src/analysis/vla_eda.py` docstring said `RoverAction` was still velocity. Now describes schema 2.0 torque and schema 1.0 velocity.
- `src/vla/evaluation.py` docstring referred to a `rollout_evaluate` function that does not exist.
- `docs/vla.md` and `README.md` described `RoverAction` as `[v, omega]`. Now schema 2.0 torque, with `LegacyVelocityAction` for schema 1.0.
- `scripts/run_lesson6_eda.py` told users to run the deleted generator.
- Historical simulation command blocks in `README.md` and `docs/vla.md` were removed and replaced by pointers. Each simulation section is headed "Removed" and keeps its findings as evidence.
- `configs/datasets.yaml`: `rover_vla_sim_approach_v1` is `DEPRECATED`, and its download instructions say the generator was removed.

## 8. Legacy code intentionally retained

- `LegacyVelocityAction` (schema 1.0) and the schema 1.0 read and write paths in `src/vla/episode.py`, `src/vla/validation.py`, `src/vla/lerobot_writer.py`, `src/vla/lerobot_adapter.py`. Existing velocity data must stay loadable, and the validator must keep accepting it.
- `"simulation"` in `VALID_SOURCES`, because legacy episodes carry that source value.
- `tests/vla/fixtures/simple_rover_episode/`: the schema 1.0 compatibility fixture, referenced by tests.
- `datasets/custom/vla/rover_episodes/approach_v1/`, the lerobot build, the splits, and `outputs/` training and evaluation results. Gitignored, historical evidence, not deleted.
- `scripts/train_rover_vla.py` and `scripts/evaluate_rover_vla.py`: they still run on schema 1.0 data. Labelled LEGACY and TODO(VLA).
- `scripts/run_lesson6_eda.py` and `src/analysis/vla_eda.py`: they produce the historical simulation EDA and also handle schema 2.0 when torque columns exist.
- Historical "Day N" sections in `README.md` and `docs/vla.md`.

## 9. Unresolved TODOs by category

- **HARDWARE (2):** camera transport and CSI mapping, telemetry, teleop input, and motor command interface are placeholders. Blocked on hardware open questions 1-6 in `docs/teleop_collection.md`. The torque mapping is blocked on how the controller accepts torque.
- **SAFETY (3):** no software ESTOP, so `X` stays disabled and `estop.available: true` is rejected. Torque action bounds are not configured. Blocked on the safety owner.
- **VLA (2):** training and evaluation accept only schema 1.0 velocity. Blocked on the torque mapping and validated physical episodes.
- **EVAL (1):** no closed-loop rollout. Blocked on a validated torque mapping and a safety envelope.
- **NAV-OWNED (1):** `scripts/demo_navigation.py` cannot run. Owned by the navigation teammate.
- **TEST (1):** CSI camera hardware test. Blocked on hardware question 3.

## 10. Current active entry points

Listed in README.md under **Current commands**, with status tags:

- `python -m pytest` (default; GPU and hardware tests excluded)
- `python scripts/collect_rover_dataset.py --config configs/teleop_collection.yaml [--preflight-only]` (blocked: hardware adapters)
- `python scripts/promote_teleop_dataset.py --session ... --output ...` (blocked: action mapping)
- `python scripts/validate_vla_dataset.py --path ... --dataset [--teleop]`
- `python scripts/build_vla_dataset.py --episodes-dir ... --repo-id ... --output ...`
- `python scripts/create_vla_splits.py ...`
- `python scripts/train_rover_vla.py ...` and `python scripts/evaluate_rover_vla.py ...` (legacy schema 1.0 only)
- `python scripts/run_lesson6_eda.py --output ...`
- Grounding: `scripts/run_grounding.py`, `scripts/evaluate_grounding.py`, `scripts/live_grounding.py` (documented in the Day 2 to Day 4 sections)

## 11. Test results

- `python -m pytest`: **519 passed, 9 deselected** (GPU and hardware markers).
- `python -m compileall -q src scripts tests`: **passes**.
- `python -m pytest -m vla_integration tests/vla/test_training_integration.py` passed (2 tests) during the simulator-removal pass. It was not rerun after this cleanup. Its code path is unchanged apart from the fixture-based dataset.
- Static checks: no unused imports and no unreferenced definitions remain, from an AST scan. ruff, flake8, and mypy are not installed, and none were added.

## 12. Intentionally NOT changed

- `src/navigation/`, `tests/navigation/`, and the navigation logic in `scripts/demo_navigation.py`. Owned by the navigation teammate. Only a TODO label was added.
- SLAM, LiDAR, motor, and safety behaviour. Nothing touched.
- Grounding and tracking algorithms. Only the duplicate `BoxXYXY` alias and an unused import changed.
- Duplicate private helpers listed in section 5.
- `.venv/`, `outputs/`, `datasets/custom/`, and other gitignored artifacts.
- Prose uses of "later" and "temporary" that are not TODOs.
- No new lint framework.

## Incident during this pass

While checking script `--help` output, `scripts/_gen_vla_fixture.py` was run. It has no argument parsing and regenerated `tests/vla/fixtures/simple_rover_episode/metadata.yaml`, adding an `action_source: null` line. That line was removed, and `git diff` shows the fixture is back to its committed content. Running `--help` on a script with no argument parsing has side effects. Avoid running scripts to check their help output unless they have argument parsing.
