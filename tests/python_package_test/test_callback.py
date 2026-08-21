# coding: utf-8
# pylint: skip-file
import sys
import unittest

import lightgbm as lgb
from lightgbm.callback import _format_eval_result

try:
    from StringIO import StringIO
except ImportError:
    from io import StringIO


class CapturedStdout(object):
    """Context manager collecting everything written to stdout."""

    def __enter__(self):
        self.value = ''
        self._stdout = sys.stdout
        self._buffer = StringIO()
        sys.stdout = self._buffer
        return self

    def __exit__(self, *args):
        self.value = self._buffer.getvalue()
        sys.stdout = self._stdout
        return False


class MockModel(object):
    """Minimal stand-in for a Booster, recording reset_parameter calls."""

    def __init__(self):
        self.reset_parameter_calls = []

    def reset_parameter(self, params):
        self.reset_parameter_calls.append(dict(params))


def make_env(evaluation_result_list, iteration=0, begin_iteration=0,
             end_iteration=10, params=None, model=None):
    return lgb.callback.CallbackEnv(
        model=model if model is not None else MockModel(),
        params=params if params is not None else {},
        iteration=iteration,
        begin_iteration=begin_iteration,
        end_iteration=end_iteration,
        evaluation_result_list=evaluation_result_list)


class TestFormatEvalResult(unittest.TestCase):

    def test_train_result(self):
        self.assertEqual(_format_eval_result(('valid_0', 'auc', 0.5, True)),
                         "valid_0's auc: 0.5")

    def test_cv_result_with_and_without_stdv(self):
        value = ('cv_agg', 'auc', 0.5, True, 0.25)
        self.assertEqual(_format_eval_result(value), "cv_agg's auc: 0.5 + 0.25")
        self.assertEqual(_format_eval_result(value, show_stdv=False), "cv_agg's auc: 0.5")

    def test_wrong_length_raises(self):
        self.assertRaises(ValueError, _format_eval_result, ('valid_0', 'auc', 0.5))


class TestPrintEvaluation(unittest.TestCase):

    def test_attributes(self):
        callback = lgb.print_evaluation()
        self.assertEqual(callback.order, 10)
        self.assertFalse(hasattr(callback, 'before_iteration'))

    def test_prints_only_on_period(self):
        callback = lgb.print_evaluation(period=2)
        with CapturedStdout() as out:
            callback(make_env([('valid_0', 'auc', 0.5, True)], iteration=0))
        self.assertEqual(out.value, '')
        with CapturedStdout() as out:
            callback(make_env([('valid_0', 'auc', 0.75, True)], iteration=1))
        self.assertEqual(out.value.strip(), "[2]\tvalid_0's auc: 0.75")

    def test_multiple_results_are_joined(self):
        callback = lgb.print_evaluation()
        results = [('valid_0', 'auc', 0.5, True), ('valid_1', 'auc', 0.25, True)]
        with CapturedStdout() as out:
            callback(make_env(results, iteration=4))
        self.assertEqual(out.value.strip(),
                         "[5]\tvalid_0's auc: 0.5\tvalid_1's auc: 0.25")

    def test_no_output_without_results_or_period(self):
        with CapturedStdout() as out:
            lgb.print_evaluation()(make_env([]))
            lgb.print_evaluation(period=0)(make_env([('valid_0', 'auc', 0.5, True)]))
        self.assertEqual(out.value, '')

    def test_show_stdv(self):
        results = [('cv_agg', 'auc', 0.5, True, 0.25)]
        with CapturedStdout() as out:
            lgb.print_evaluation(show_stdv=False)(make_env(results))
        self.assertEqual(out.value.strip(), "[1]\tcv_agg's auc: 0.5")


class TestRecordEvaluation(unittest.TestCase):

    def test_attributes(self):
        callback = lgb.record_evaluation({})
        self.assertEqual(callback.order, 20)

    def test_non_dict_raises(self):
        self.assertRaises(TypeError, lgb.record_evaluation, [])

    def test_passed_dict_is_cleared(self):
        eval_result = {'stale': 'value'}
        lgb.record_evaluation(eval_result)
        self.assertEqual(eval_result, {})

    def test_records_history_of_every_dataset_and_metric(self):
        eval_result = {}
        callback = lgb.record_evaluation(eval_result)
        for i, (auc, l2) in enumerate([(0.5, 1.0), (0.75, 0.5)]):
            callback(make_env([('valid_0', 'auc', auc, True),
                               ('valid_0', 'l2', l2, False)], iteration=i))
        self.assertEqual(sorted(eval_result.keys()), ['valid_0'])
        self.assertEqual(eval_result['valid_0']['auc'], [0.5, 0.75])
        self.assertEqual(eval_result['valid_0']['l2'], [1.0, 0.5])

    def test_records_multiple_datasets(self):
        eval_result = {}
        callback = lgb.record_evaluation(eval_result)
        callback(make_env([('valid_0', 'auc', 0.5, True),
                           ('valid_1', 'auc', 0.25, True)]))
        self.assertEqual(sorted(eval_result.keys()), ['valid_0', 'valid_1'])
        self.assertEqual(eval_result['valid_1']['auc'], [0.25])


class TestResetParameter(unittest.TestCase):

    def test_attributes(self):
        callback = lgb.reset_parameter(learning_rate=[0.1])
        self.assertEqual(callback.order, 10)
        self.assertTrue(callback.before_iteration)

    def test_list_of_values(self):
        callback = lgb.reset_parameter(learning_rate=[0.1, 0.05, 0.05])
        model, params = MockModel(), {}
        for i in range(3):
            callback(make_env([], iteration=i, begin_iteration=0, end_iteration=3,
                              params=params, model=model))
        # the third round keeps the value of the second one, so it is not reset again
        self.assertEqual(model.reset_parameter_calls,
                         [{'learning_rate': 0.1}, {'learning_rate': 0.05}])
        self.assertEqual(params, {'learning_rate': 0.05})

    def test_list_respects_begin_iteration_offset(self):
        callback = lgb.reset_parameter(learning_rate=[0.1, 0.05])
        model = MockModel()
        callback(make_env([], iteration=6, begin_iteration=5, end_iteration=7, model=model))
        self.assertEqual(model.reset_parameter_calls, [{'learning_rate': 0.05}])

    def test_wrong_list_length_raises(self):
        callback = lgb.reset_parameter(learning_rate=[0.1, 0.05])
        self.assertRaises(ValueError, callback,
                          make_env([], begin_iteration=0, end_iteration=3))

    def test_callable_value(self):
        callback = lgb.reset_parameter(learning_rate=lambda i: 0.1 * (0.5 ** i))
        model = MockModel()
        for i in range(3):
            callback(make_env([], iteration=i, model=model))
        self.assertEqual(model.reset_parameter_calls,
                         [{'learning_rate': 0.1}, {'learning_rate': 0.05},
                          {'learning_rate': 0.025}])

    def test_several_parameters_at_once(self):
        callback = lgb.reset_parameter(bagging_fraction=[0.7], feature_fraction=[0.8])
        model = MockModel()
        callback(make_env([], begin_iteration=0, end_iteration=1, model=model))
        self.assertEqual(len(model.reset_parameter_calls), 1)
        self.assertEqual(model.reset_parameter_calls[0],
                         {'bagging_fraction': 0.7, 'feature_fraction': 0.8})

    def test_unchanged_value_is_not_reset(self):
        callback = lgb.reset_parameter(learning_rate=[0.1])
        model = MockModel()
        callback(make_env([], begin_iteration=0, end_iteration=1,
                          params={'learning_rate': 0.1}, model=model))
        self.assertEqual(model.reset_parameter_calls, [])

    def test_forbidden_parameters_raise(self):
        for key in ['num_class', 'boosting_type', 'metric']:
            callback = lgb.reset_parameter(**{key: [1]})
            self.assertRaises(RuntimeError, callback,
                              make_env([], begin_iteration=0, end_iteration=1))


class TestEarlyStopping(unittest.TestCase):

    def test_attributes(self):
        callback = lgb.early_stopping(5)
        self.assertEqual(callback.order, 30)

    def test_no_evaluation_result_raises(self):
        callback = lgb.early_stopping(5, verbose=False)
        self.assertRaises(ValueError, callback, make_env([]))

    def test_stops_when_higher_is_better_metric_stops_improving(self):
        callback = lgb.early_stopping(2, verbose=False)
        scores = [0.5, 0.4, 0.4, 0.4]
        with self.assertRaises(lgb.callback.EarlyStopException) as raised:
            for i, score in enumerate(scores):
                callback(make_env([('valid_0', 'auc', score, True)],
                                  iteration=i, end_iteration=len(scores)))
        self.assertEqual(raised.exception.best_iteration, 0)
        self.assertEqual(raised.exception.best_score,
                         [('valid_0', 'auc', 0.5, True)])

    def test_stops_when_lower_is_better_metric_stops_improving(self):
        callback = lgb.early_stopping(1, verbose=False)
        with self.assertRaises(lgb.callback.EarlyStopException) as raised:
            for i, score in enumerate([1.0, 0.5, 0.6, 0.7]):
                callback(make_env([('valid_0', 'l2', score, False)],
                                  iteration=i, end_iteration=10))
        self.assertEqual(raised.exception.best_iteration, 1)
        self.assertEqual(raised.exception.best_score, [('valid_0', 'l2', 0.5, False)])

    def test_improving_scores_stop_at_last_iteration(self):
        callback = lgb.early_stopping(5, verbose=False)
        scores = [0.5, 0.6, 0.7]
        with self.assertRaises(lgb.callback.EarlyStopException) as raised:
            for i, score in enumerate(scores):
                callback(make_env([('valid_0', 'auc', score, True)],
                                  iteration=i, end_iteration=len(scores)))
        self.assertEqual(raised.exception.best_iteration, len(scores) - 1)
        self.assertEqual(raised.exception.best_score,
                         [('valid_0', 'auc', 0.7, True)])

    def test_checks_all_datasets(self):
        callback = lgb.early_stopping(1, verbose=False)
        # the second dataset keeps improving, the first one does not
        with self.assertRaises(lgb.callback.EarlyStopException) as raised:
            for i, (first, second) in enumerate([(0.5, 0.5), (0.4, 0.6), (0.3, 0.7)]):
                callback(make_env([('valid_0', 'auc', first, True),
                                   ('valid_1', 'auc', second, True)],
                                  iteration=i, end_iteration=10))
        self.assertEqual(raised.exception.best_iteration, 0)

    def test_verbose_output(self):
        callback = lgb.early_stopping(1)
        with CapturedStdout() as out:
            try:
                for i, score in enumerate([0.5, 0.4, 0.4]):
                    callback(make_env([('valid_0', 'auc', score, True)],
                                      iteration=i, end_iteration=10))
            except lgb.callback.EarlyStopException:
                pass
        self.assertIn("Training until validation scores don't improve for 1 rounds",
                      out.value)
        self.assertIn('Early stopping, best iteration is', out.value)

    def test_verbose_output_without_early_stopping(self):
        callback = lgb.early_stopping(5)
        with CapturedStdout() as out:
            try:
                callback(make_env([('valid_0', 'auc', 0.5, True)],
                                  iteration=0, end_iteration=1))
            except lgb.callback.EarlyStopException:
                pass
        self.assertIn('Did not meet early stopping', out.value)
