"""Accept actual standard-route stage bindings for a numeric-only export.

This is an operational adapter, not a scientific implementation or V5 receipt.
Private paths are consumed locally; public metadata retains only their hashes.
"""
import json
import math
from pathlib import Path
import tempfile

from scripts import build_mistral_public_reproduction_bundle as export

STAGES = ('a0_query', 'repair', 'a1_likelihood', 'witness_replay', 'answer_semantics',
          'hgb_signal', 'gbv', 'prelabel', 'action_seal', 'outcomes', 'analysis')
DESIGN_SHA = 'bab60794983a1eb3211cfd1668a18a817065d4f8b705ad9743467b1f4bddafdb'
DEV_ACCEPT_SHA = '13b8a853bbf62bc44259b9242063fec6c514f1e6a742e147b380c45195006dad'
POLICY_SHA = 'bced00cdfe74689e40a66c975ad45e2ca5d6683592bc9593b3c79b86e5b10aa6'
POLICY_FREEZE_SHA = '495cb9e95c254458063b169b6bf48ecc360d7bf068decfe5c8624d0487e2ad00'
ANALYSIS_VALIDATION_SHA = '635b11f2b1782c0670f094a1e0b0ec8ffc644f282666a5ebfe622e4ff356e718'
CLIENT_ACCEPTANCE_SHA = 'e9a4666e2ff015a5af26de6741254e5cd9030ac7cffd86a126396bf2b136d94d'


def need(value, message):
    if not value:
        raise RuntimeError(message)


def checked_record(record):
    p = Path(record['path']).resolve()
    need(p.is_file() and p.stat().st_size == record['size_bytes']
         and export.sha256(p) == record['sha256'], 'STANDARD_RECORD_BINDING')
    return p


def check_terminal(work, terminal, work_sha, action_id):
    need(terminal.get('status') == 'PASS_PROCESS_EXIT_ONLY'
         and terminal.get('exit_code') == 0 and terminal.get('timed_out') is False
         and terminal.get('run_id') == work.get('run_id')
         and terminal.get('action_id') == action_id
         and terminal.get('work_sha256') == work_sha
         and terminal.get('freeze_sha256') == work.get('freeze_sha256')
         and set(work.get('actions', {})) == {action_id}, 'STANDARD_TERMINAL_BINDING')


def check_registry_shape(registry):
    need(registry.get('status') == 'PASS_CLIENT_STANDARD_MISTRAL_SOURCE_BOUND_STAGE_REGISTRY'
         and set(registry.get('stages', {})) == set(STAGES), 'EXACT_ELEVEN_STAGES')


def classify(rows):
    need(len(rows) == 2 and {r['right'] for r in rows} == {'HGB_ONLY_R', 'GBV_ONLY_R'},
         'EXACT_PRIMARY_COMPARISONS')
    passed = []
    for row in rows:
        need(row['left'] == 'HGB_GBV_R', 'PRIMARY_METHOD')
        ranges = [row['endpoints'][name]['adjusted_percentile_range_pp']
                  for name in ('em_difference_pp', 'damage_rate_difference_pp')]
        need(all(len(x) == 2 and all(type(n) in (int, float) and math.isfinite(n) for n in x)
                 and x[0] <= x[1] for x in ranges), 'FINITE_ADJUSTED_RANGES')
        joint = ranges[0][0] > 0 and ranges[1][1] < 0
        need(row['joint_em_improvement_and_damage_reduction'] is joint, 'JOINT_FLAG')
        passed.append(joint)
    category = ('PASS_SECOND_READER_POSITIVE_REPLICATION' if all(passed) else
                'MIXED_SECOND_READER_EVIDENCE' if any(passed) else
                'NO_POSITIVE_SECOND_READER_REPLICATION')
    return category, any(passed)


def sanitized_failure_ledger(index_path):
    """Retain original missing-cache snapshots as disclosed, unauthenticated bytes."""
    index = export.read_json(index_path)
    missing = index.get('missing_snapshot_records', [])
    for row in missing:
        p = Path(row['path'])
        need(p.parent.name == '__pycache__' and p.name in {
             'build_mistral_private_failure_index_v2.cpython-310.pyc',
             'test_build_mistral_private_failure_index_v2.cpython-310.pyc'},
             'ONLY_GENERATED_CACHE_GAP')
        checked_record(row['unchanged_support_source'])
    with tempfile.TemporaryDirectory(prefix='reliablerag-failure-ledger-') as directory:
        available = dict(index, missing_snapshot_records=[])
        available_path = Path(directory) / 'available.json'
        available_path.write_bytes((json.dumps(available) + '\n').encode())
        ledger = export.sanitized_failure_ledger(available_path)
    ledger['private_failure_index_sha256'] = export.sha256(index_path)
    ledger['missing_generated_cache_snapshots'] = len(missing)
    ledger['scope'] = 'Recorded failures/supersessions/diagnostics; missing generated-cache bytes are disclosed, not authenticated.'
    for row in missing:
        ledger['failures'].append({'failure_id': f"failure-{len(ledger['failures']):04d}",
            'source_size_bytes': row['size_bytes'], 'source_sha256': row['sha256'],
            'source_format': 'pyc', 'status': 'MISSING_GENERATED_CACHE_SNAPSHOT',
            'stage': 'failure_inventory_support', 'source_bytes_authenticated': False,
            'hash_scope': 'EXPECTED_PRIOR_SNAPSHOT_ONLY', 'unchanged_support_source_sha256': row['unchanged_support_source']['sha256'],
            'diagnostic_present': False, 'diagnostic_redacted': True,
            'traceback_present_and_redacted': False})
    ledger['failure_count'] = len(ledger['failures'])
    return ledger


def failure_in_scope(alias, original_scope):
    """Every file below an explicitly declared standard output is in scope."""
    return alias.startswith('mistral_standard_output_') or original_scope


def check_execution(records, stage, mode, namespace=None):
    paths = {k: checked_record(v) for k, v in records.items()}
    work = export.read_json(paths['work'])
    freeze = export.read_json(paths['freeze'])
    terminal = export.read_json(paths['result'])
    entry = export.read_json(paths['entry'])
    consumed = export.read_json(paths['consumed'])
    launch = export.read_json(paths['launch'])
    action_id = stage + ':' + mode
    check_terminal(work, terminal, export.sha256(paths['work']), action_id)
    need(export.sha256(paths['freeze']) == work['freeze_sha256']
         and freeze['status'] == 'FROZEN_STANDARD_MISTRAL_SCIENTIFIC_EXECUTION'
         and freeze['source_commit'] == work['source_commit']
         and freeze['scientific_design_sha256'] == DESIGN_SHA, 'STANDARD_WORK_FREEZE')
    need(entry['status'] == 'CHILD_CONTEXT_VERIFIED'
         and entry['action_id'] == action_id and entry['pid'] == terminal['child_pid']
         and consumed['source_commit'] == work['source_commit']
         and consumed['work_sha256'] == export.sha256(paths['work'])
         and consumed['run_id'] == work['run_id'] and consumed['action_id'] == action_id,
         'STANDARD_REAL_CHILD_BINDING')
    for key, name in (('stdout_sha256', 'stdout'), ('stderr_sha256', 'stderr'),
                      ('io_sha256', 'io'), ('verified_sha256', 'verified')):
        need(terminal[key] == export.sha256(paths[name]), 'STANDARD_TERMINAL_FILE_BINDING')
    need(entry['verified_sha256'] == terminal['verified_sha256']
         and launch['verified_sha256'] == terminal['verified_sha256'], 'STANDARD_VERIFIED_CONTEXT')
    need(freeze['source_manifest_sha256'] == export.sha256(paths['source_manifest']),
         'STANDARD_SOURCE_MANIFEST_BINDING')
    argv = launch['command']
    for flag, expected in (('--work', paths['work']), ('--freeze', paths['freeze']),
                           ('--source-manifest', paths['source_manifest'])):
        need(Path(argv[argv.index(flag) + 1]).resolve() == expected, 'STANDARD_LAUNCH_BINDING')
    need(argv[argv.index('--action-id') + 1] == action_id
         and not (paths['result'].parent / 'STOP.json').exists(), 'STANDARD_NONFAILED_TERMINAL')
    if namespace is not None:
        output = Path(work['actions'][action_id]['output_namespace']).resolve()
        need(namespace == output or namespace.is_relative_to(output), 'STANDARD_OUTPUT_BINDING')
    return work


def load(registry_path, development_root, development_acceptance):
    registry = export.read_json(registry_path)
    check_registry_shape(registry)
    stages = {}
    accepted_stages = {}
    for name in STAGES:
        row = registry['stages'][name]
        namespace = Path(row['namespace']).resolve()
        validation_path = checked_record(row['validation'])
        receipt = export.read_json(namespace / 'STAGE_RECEIPT.json')
        validation = export.read_json(validation_path)
        need(receipt['status'] == row['producer_status']
             and validation['status'] == row['validation_status']
             and validation['producer_receipt_sha256'] == export.sha256(namespace / 'STAGE_RECEIPT.json'),
             'STANDARD_SCIENTIFIC_VALIDATION_BINDING')
        export.verify_manifest(namespace)
        producer = check_execution(row['producer'], name, 'producer', namespace)
        check_execution(row['validator'], name, 'validator', validation_path.parent)
        need(receipt.get('source_commit') == producer['source_commit'], 'STANDARD_PRODUCER_SOURCE')
        for key, value in row['required_validation'].items():
            need(validation.get(key) == value, 'STANDARD_COMPLETE_STAGE:' + name + ':' + key)
        accepted_stages[name] = {'namespace': namespace, 'validation_path': validation_path,
            'receipt': receipt, 'validation': validation, 'data': {},
            'receipt_sha256': export.sha256(namespace / 'STAGE_RECEIPT.json'),
            'manifest_sha256': export.sha256(namespace / 'SHA256_MANIFEST.json'),
            'validation_sha256': export.sha256(validation_path)}
        if name in {'prelabel', 'action_seal', 'outcomes', 'analysis'}:
            stages['test_' + ('action_seal' if name == 'action_seal' else name)] = export.validate_stage(
                namespace, validation_path, row['producer_status'], row['validation_status'], row['bindings'])
    need(accepted_stages['analysis']['validation_sha256'] == ANALYSIS_VALIDATION_SHA,
         'STANDARD_PINNED_FULL_ANALYSIS')
    client_path = checked_record(registry['client_acceptance'])
    need(export.sha256(client_path) == CLIENT_ACCEPTANCE_SHA
         and export.read_json(client_path)['scientific_experiment_accepted'] is True,
         'STANDARD_CLIENT_ACCEPTANCE_PIN')
    policy = checked_record(registry['claim_policy'])
    frozen = checked_record(registry['claim_policy_freeze'])
    need(export.sha256(policy) == POLICY_SHA and export.sha256(frozen) == POLICY_FREEZE_SHA,
         'ORIGINAL_BEFORE_RESULT_POLICY_PINS')
    policy_value = export.read_json(policy); frozen_value = export.read_json(frozen)
    need(policy_value['status'] == 'FROZEN_PROSPECTIVE_MISTRAL_FINAL_CLAIM_POLICY'
         and frozen_value['status'] == 'PASS_PROSPECTIVE_FINAL_CLAIM_AUDIT_FREEZE'
         and frozen_value['formal_test_namespace_exists'] is False
         and frozen_value['mistral_intervals_exists'] is False
         and frozen_value['test_outcome_values_read'] == 0
         and frozen_value['bindings']['policy']['sha256'] == POLICY_SHA,
         'ORIGINAL_PROSPECTIVE_POLICY_SCOPE')
    dev_path = development_acceptance.resolve()
    need(export.sha256(dev_path) == DEV_ACCEPT_SHA
         and export.read_json(dev_path)['status']
         == 'PASS_CLIENT_MISTRAL_DEVELOPMENT_TUNING_ACCEPTANCE_V2_SCHEMA_RECOVERY',
         'ACTUAL_DEVELOPMENT_V2_ACCEPTANCE')
    manifest = export.read_json(dev_path.parent / 'SHA256_MANIFEST.json')
    declared = {checked_record(dict(r, path=str(dev_path.parent / r['path']))) for r in manifest['files']}
    need(manifest['exact_recursive_coverage'] is True
         and {p.resolve() for p in dev_path.parent.rglob('*') if p.is_file()}
         == declared | {(dev_path.parent / 'SHA256_MANIFEST.json').resolve()}, 'DEV_CLIENT_EXACT_NAMESPACE')
    dev_specs = (
        ('prelabel', 'PASS_MISTRAL_DEVELOPMENT_PRELABEL_PENDING_INDEPENDENT',
         'PASS_INDEPENDENT_MISTRAL_DEVELOPMENT_PRELABEL_FREEZE', {'prelabel_rows_sha256': 'PRELABEL_ROWS.jsonl'}),
        ('development_outcomes', 'PASS_MISTRAL_DEVELOPMENT_OUTCOMES_PENDING_INDEPENDENT',
         'PASS_INDEPENDENT_MISTRAL_DEVELOPMENT_OUTCOMES', {'development_outcomes_sha256': 'DEVELOPMENT_OUTCOMES.jsonl'}),
        ('tuning', 'PASS_MISTRAL_DEVELOPMENT_TUNING_PENDING_INDEPENDENT',
         'PASS_INDEPENDENT_MISTRAL_DEVELOPMENT_TUNING', {'tuning_results_sha256': 'TUNING_RESULTS.json', 'fit_events_sha256': 'FIT_EVENTS.jsonl'}))
    for name, producer, validator, bindings in dev_specs:
        stages['development_' + name if name != 'development_outcomes' else name] = export.validate_stage(
            development_root / name, development_root / (name + '_validation/VALIDATION.json'),
            producer, validator, bindings)
    intervals = export.read_json(accepted_stages['analysis']['namespace'] / 'INTERVALS.json')
    category, positive = classify(intervals['reallocated']['primary_comparisons'])
    return {
        'standard_stage_registry_sha256': export.sha256(registry_path),
        'development_client_acceptance_sha256': DEV_ACCEPT_SHA,
        'client_audit_sha256': CLIENT_ACCEPTANCE_SHA,
        'interpretation_lock_sha256': POLICY_SHA,
        'original_policy_freeze_sha256': POLICY_FREEZE_SHA,
        'qualification_category': category, 'positive_replication_claim_allowed': positive,
        'reader': 'mistralai/Mistral-7B-Instruct-v0.3',
        'reader_revision': 'c170c708c41dac9275d15a8fff4eca08d52bab71',
        'deployment': 'NF4/double-quant/BF16', 'stages_independently_accepted': 11,
        'source_bound_process_terminals': 22,
        'scope': 'Actual standard-route prospective execution; no V5 or historical fit-time certification.'}, stages
