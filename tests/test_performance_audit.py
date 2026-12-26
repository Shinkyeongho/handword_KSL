"""Offset boundary and timestamp-scope checks for the record-audit tool."""
import unittest

import support  # noqa: F401  tools 폴더를 import 경로에 넣습니다.
from toolkit.performance.job import EXPECTED_REJECTIONS, audit_job
from toolkit.performance.offsets import offset_lag
from toolkit.performance.recovery import audit_recovery
from toolkit.performance.values import timestamp_span_seconds


class OffsetAudit(unittest.TestCase):
    def row(self, end=11, processed=10, partition=0):
        return dict(topic='example-events', partition=partition,
                    kafka_end_offset_exclusive=end, spark_success_end_offset_exclusive=processed)

    def test_exclusive_offsets_have_no_extra_plus_one(self):
        self.assertEqual(offset_lag([self.row()])['total_offset_lag'], 1)

    def test_caught_up_is_zero_only_when_both_positions_exist(self):
        self.assertEqual(offset_lag([self.row(11, 11)])['total_offset_lag'], 0)

    def test_missing_processed_offset_is_unknown(self):
        self.assertIsNone(offset_lag([self.row(processed=None)])['total_offset_lag'])

    def test_empty_snapshot_is_not_zero(self):
        self.assertIsNone(offset_lag([])['total_offset_lag'])

    def test_partition_sum_is_scoped(self):
        self.assertEqual(offset_lag([self.row(), self.row(20, 17, 1)])['total_offset_lag'], 4)

    def test_mismatched_position_is_rejected(self):
        with self.assertRaises(ValueError):
            offset_lag([self.row(10, 11)])

    def test_duplicate_partition_is_rejected(self):
        with self.assertRaises(ValueError):
            offset_lag([self.row(), self.row()])

    def test_boolean_or_negative_offsets_are_rejected(self):
        for invalid in (True, -1):
            with self.assertRaises(ValueError):
                offset_lag([self.row(end=invalid)])


class TimeAudit(unittest.TestCase):
    def test_exact_saved_microsecond_span(self):
        self.assertEqual(timestamp_span_seconds('2000-01-01T00:00:00.000000Z', '2000-01-01T00:00:09.661119Z'), 9.661119)

    def test_naive_clock_is_rejected(self):
        with self.assertRaises(ValueError):
            timestamp_span_seconds('2000-01-01T00:00:00', '2000-01-01T00:00:01')

    def test_negative_span_is_rejected(self):
        with self.assertRaises(ValueError):
            timestamp_span_seconds('2000-01-01T00:00:01Z', '2000-01-01T00:00:00Z')


def recovery_report():
    """기록 하나가 있던 원장에 이벤트 하나를 더하고 세 번 다시 보낸 시험입니다."""
    return {'status': 'passed', 'phase': 'done', 'baseline': {'ledger': {'1': {'fingerprint': 'a'}}},
            'final_snapshot': {'ledger': {'1': {'fingerprint': 'a'}, '2': {'fingerprint': 'b'}},
                               'states': {'completed': 2}},
            'checks': {'finish-spark': ['작업 1건 확인', '중복 3회 확인']}, 'duplicate_events_sent': 3,
            'checkpoint_before': {'binding_sha256': 'x', 'commit': 1},
            'checkpoint_after': {'binding_sha256': 'x', 'commit': 2}}


class RecoveryAudit(unittest.TestCase):
    def test_passed_scenario(self):
        result = audit_recovery(recovery_report())
        self.assertEqual((result['start_ledger_records'], result['final_ledger_records']), (1, 2))
        self.assertEqual(result['checkpoint_batch_ids'], [1, 2])

    def test_reports_that_do_not_prove_recovery_are_refused(self):
        changes = {
            'not passed': lambda report: report.update(status='failed'),
            'record lost': lambda report: report['final_snapshot'].update(ledger={'2': {}, '3': {}}),
            'record changed': lambda report: report['final_snapshot']['ledger'].update({'1': {'fingerprint': 'c'}}),
            'nothing new': lambda report: report['final_snapshot']['ledger'].pop('2'),
            'fewer repeats': lambda report: report.update(duplicate_events_sent=2),
            'other checkpoint': lambda report: report['checkpoint_after'].update(binding_sha256='y'),
            'no progress': lambda report: report['checkpoint_after'].update(commit=1)}
        for name, change in changes.items():
            report = recovery_report()
            change(report)
            with self.subTest(change=name), self.assertRaises(ValueError):
                audit_recovery(report)


class JobAudit(unittest.TestCase):
    def report(self, duration=12.5, **changes):
        job = {'status': 'completed', 'created_at': '2000-01-01T00:00:00Z', 'updated_at': '2000-01-01T00:00:02Z',
               'result': {'feature_inference_ms': duration}}
        return {'passed': len(EXPECTED_REJECTIONS), 'checks': list(EXPECTED_REJECTIONS), 'job_result': job, **changes}

    def test_passed_job(self):
        result = audit_job(self.report())
        self.assertEqual((result['created_to_completed_state_seconds'], result['feature_inference_ms']), (2, 12.5))
        self.assertEqual(result['expected_rejection_test_cases'], {'409': 1, '422': 1, '404': 2})

    def test_wrong_durations_are_refused(self):
        for duration in (True, '3', None, -1, float('nan'), float('inf')):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                audit_job(self.report(duration))

    def test_missing_rejection_checks_are_refused(self):
        for changes in ({'passed': 3}, {'passed': 0, 'checks': []}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                audit_job(self.report(**changes))


if __name__ == '__main__':
    unittest.main()
