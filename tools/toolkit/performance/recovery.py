"""Spark를 껐다 켠 복구 시험의 보고서입니다."""
from .values import nonnegative_int

EXPECTED_REPEATS = 3


def _compare_ledgers(before, after):
    """새로 생긴 기록 수를 돌려줍니다. 원래 기록이 사라지거나 바뀌었으면 ValueError입니다."""
    if set(before) - set(after) or any(after[key] != value for key, value in before.items()):
        raise ValueError('Original fingerprint/event_time records changed or disappeared')
    return len(set(after) - set(before))


def _check_scenario(report, added):
    checks = report['checks'].get('finish-spark', [])
    if added != 1 or not all(any(words in line for line in checks) for words in ('작업 1건', '중복 3회')):
        raise ValueError('Unexpected recovery scenario or missing scenario assertions')
    repeats = nonnegative_int(report['duplicate_events_sent'], 'duplicate_events_sent')
    if repeats != EXPECTED_REPEATS:
        raise ValueError('This saved scenario expects exactly three duplicate deliveries')
    return repeats


def _check_checkpoints(before, after):
    if before['binding_sha256'] != after['binding_sha256'] or after['commit'] <= before['commit']:
        raise ValueError('Checkpoint binding or batch progression does not match the scenario')


def audit_recovery(report):
    if report.get('status') != 'passed' or report.get('phase') != 'done':
        raise ValueError('A completed, passed scenario report is required')
    before, after = report['baseline']['ledger'], report['final_snapshot']['ledger']
    added = _compare_ledgers(before, after)
    repeats = _check_scenario(report, added)
    checkpoints = report['checkpoint_before'], report['checkpoint_after']
    _check_checkpoints(*checkpoints)
    return {
        'scope': 'saved single-worker Spark-restart phase; not current production totals',
        'start_ledger_records': len(before), 'new_target_events': 1,
        'final_ledger_records': len(after), 'newly_stored_unique_events': added,
        'target_unstored_before_restart': 1, 'target_unstored_after_restart': 0,
        'duplicate_redeliveries': repeats, 'duplicate_extra_records': 0,
        'original_fingerprint_or_event_time_changes': 0,
        'final_failed_state_records': report['final_snapshot']['states'].get('failed', 0),
        'checkpoint_batch_ids': [checkpoint['commit'] for checkpoint in checkpoints],
        'broker_wide_offset_lag': None,
        'basis': 'snapshots plus assertions in the passed recovery scenario',
    }
