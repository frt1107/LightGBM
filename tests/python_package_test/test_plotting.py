# coding: utf-8
# pylint: skip-file
import unittest
import warnings

import lightgbm as lgb
from lightgbm.plotting import check_not_tuple_of_2_elements
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

try:
    import matplotlib
    matplotlib.use('Agg')
    matplotlib_installed = True
except ImportError:
    matplotlib_installed = False


class TestBasic(unittest.TestCase):

    @unittest.skipIf(not matplotlib_installed, 'matplotlib not installed')
    def test_plot_importance(self):
        X_train, _, y_train, _ = train_test_split(*load_breast_cancer(True), test_size=0.1, random_state=1)
        train_data = lgb.Dataset(X_train, y_train)

        params = {
            "objective": "binary",
            "verbose": -1,
            "num_leaves": 3
        }
        gbm0 = lgb.train(params, train_data, num_boost_round=10)
        ax0 = lgb.plot_importance(gbm0)
        self.assertIsInstance(ax0, matplotlib.axes.Axes)
        self.assertEqual(ax0.get_title(), 'Feature importance')
        self.assertEqual(ax0.get_xlabel(), 'Feature importance')
        self.assertEqual(ax0.get_ylabel(), 'Features')
        self.assertLessEqual(len(ax0.patches), 30)

        gbm1 = lgb.LGBMClassifier(n_estimators=10, num_leaves=3, silent=True)
        gbm1.fit(X_train, y_train)

        ax1 = lgb.plot_importance(gbm1, color='r', title='t', xlabel='x', ylabel='y')
        self.assertIsInstance(ax1, matplotlib.axes.Axes)
        self.assertEqual(ax1.get_title(), 't')
        self.assertEqual(ax1.get_xlabel(), 'x')
        self.assertEqual(ax1.get_ylabel(), 'y')
        self.assertLessEqual(len(ax1.patches), 30)
        for patch in ax1.patches:
            self.assertTupleEqual(patch.get_facecolor(), (1., 0, 0, 1.))  # red

        ax2 = lgb.plot_importance(gbm0, color=['r', 'y', 'g', 'b'],
                                  title=None, xlabel=None, ylabel=None)
        self.assertIsInstance(ax2, matplotlib.axes.Axes)
        self.assertEqual(ax2.get_title(), '')
        self.assertEqual(ax2.get_xlabel(), '')
        self.assertEqual(ax2.get_ylabel(), '')
        self.assertLessEqual(len(ax2.patches), 30)
        self.assertTupleEqual(ax2.patches[0].get_facecolor(), (1., 0, 0, 1.))  # r
        self.assertTupleEqual(ax2.patches[1].get_facecolor(), (.75, .75, 0, 1.))  # y
        self.assertTupleEqual(ax2.patches[2].get_facecolor(), (0, .5, 0, 1.))  # g
        self.assertTupleEqual(ax2.patches[3].get_facecolor(), (0, 0, 1., 1.))  # b

    @unittest.skip('Graphviz are not executables on Travis')
    def test_plot_tree(self):
        pass

    @unittest.skipIf(not matplotlib_installed, 'matplotlib not installed')
    def test_plot_metrics(self):
        X_train, X_test, y_train, y_test = train_test_split(*load_breast_cancer(True), test_size=0.1, random_state=1)
        train_data = lgb.Dataset(X_train, y_train)
        test_data = lgb.Dataset(X_test, y_test, reference=train_data)

        params = {
            "objective": "binary",
            "metric": {"binary_logloss", "binary_error"},
            "verbose": -1,
            "num_leaves": 3
        }

        evals_result0 = {}
        gbm0 = lgb.train(params, train_data,
                         valid_sets=[train_data, test_data],
                         valid_names=['v1', 'v2'],
                         num_boost_round=10,
                         evals_result=evals_result0,
                         verbose_eval=False)
        ax0 = lgb.plot_metric(evals_result0)
        self.assertIsInstance(ax0, matplotlib.axes.Axes)
        self.assertEqual(ax0.get_title(), 'Metric during training')
        self.assertEqual(ax0.get_xlabel(), 'Iterations')
        self.assertIn(ax0.get_ylabel(), {'binary_logloss', 'binary_error'})
        ax0 = lgb.plot_metric(evals_result0, metric='binary_error')
        ax0 = lgb.plot_metric(evals_result0, metric='binary_logloss', dataset_names=['v2'])

        evals_result1 = {}
        gbm1 = lgb.train(params, train_data,
                         num_boost_round=10,
                         evals_result=evals_result1,
                         verbose_eval=False)
        self.assertRaises(ValueError, lgb.plot_metric, evals_result1)

        gbm2 = lgb.LGBMClassifier(n_estimators=10, num_leaves=3, silent=True)
        gbm2.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        ax2 = lgb.plot_metric(gbm2, title=None, xlabel=None, ylabel=None)
        self.assertIsInstance(ax2, matplotlib.axes.Axes)
        self.assertEqual(ax2.get_title(), '')
        self.assertEqual(ax2.get_xlabel(), '')
        self.assertEqual(ax2.get_ylabel(), '')


class TestPlottingWithoutModel(unittest.TestCase):
    """Tests of the parts of the plotting module that need no trained model."""

    def test_check_not_tuple_of_2_elements(self):
        self.assertIsNone(check_not_tuple_of_2_elements((1, 2)))
        for obj in [[1, 2], (1,), (1, 2, 3), 1, None]:
            self.assertRaises(TypeError, check_not_tuple_of_2_elements, obj)
        try:
            check_not_tuple_of_2_elements([1, 2], 'figsize')
        except TypeError as e:
            self.assertEqual(str(e), 'figsize must be a tuple of 2 elements.')

    def test_wrong_booster_type_raises(self):
        for func in [lgb.plot_importance, lgb.create_tree_digraph]:
            self.assertRaises(TypeError, func, 'not_a_booster')
        self.assertRaises(TypeError, lgb.plot_metric, 'not_a_dict')

    @unittest.skipIf(not matplotlib_installed, 'matplotlib not installed')
    def test_plot_metric_from_eval_results_dict(self):
        eval_results = {'v1': {'l2': [1.0, 0.5, 0.25]},
                        'v2': {'l2': [2.0, 1.5, 1.0]}}
        ax = lgb.plot_metric(eval_results)
        self.assertIsInstance(ax, matplotlib.axes.Axes)
        self.assertEqual(ax.get_title(), 'Metric during training')
        self.assertEqual(ax.get_xlabel(), 'Iterations')
        self.assertEqual(ax.get_ylabel(), 'l2')  # ylabel='auto' uses metric name
        self.assertEqual(len(ax.get_lines()), 2)
        self.assertEqual(list(ax.get_lines()[0].get_ydata()), [1.0, 0.5, 0.25])
        self.assertEqual(ax.get_xlim(), (0, 3))
        # y limits are padded by 20% of the range of all plotted datasets
        self.assertEqual(ax.get_ylim(), (0.25 - 1.75 * 0.2, 2.0 + 1.75 * 0.2))

    @unittest.skipIf(not matplotlib_installed, 'matplotlib not installed')
    def test_plot_metric_custom_axes_labels_and_limits(self):
        eval_results = {'v1': {'l2': [1.0, 0.5]}}
        ax = lgb.plot_metric(eval_results, title=None, xlabel=None, ylabel=None,
                             xlim=(0, 5), ylim=(0, 2), figsize=(4, 3), grid=False)
        self.assertEqual(ax.get_title(), '')
        self.assertEqual(ax.get_xlabel(), '')
        self.assertEqual(ax.get_ylabel(), '')
        self.assertEqual(ax.get_xlim(), (0, 5))
        self.assertEqual(ax.get_ylim(), (0, 2))
        self.assertRaises(TypeError, lgb.plot_metric, eval_results, figsize=[4, 3])
        self.assertRaises(TypeError, lgb.plot_metric, eval_results, xlim=[0, 5])
        self.assertRaises(TypeError, lgb.plot_metric, eval_results, ylim=[0, 2])

    @unittest.skipIf(not matplotlib_installed, 'matplotlib not installed')
    def test_plot_metric_selects_and_validates_metric(self):
        eval_results = {'v1': {'l1': [1.0, 0.5], 'l2': [2.0, 1.0]}}
        ax = lgb.plot_metric(eval_results, metric='l1')
        self.assertEqual(ax.get_ylabel(), 'l1')
        self.assertEqual(list(ax.get_lines()[0].get_ydata()), [1.0, 0.5])
        self.assertRaises(KeyError, lgb.plot_metric, eval_results, metric='l3')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            lgb.plot_metric(eval_results)
        self.assertEqual(len(caught), 1)
        self.assertIn('more than one metric available', str(caught[0].message))

    @unittest.skipIf(not matplotlib_installed, 'matplotlib not installed')
    def test_plot_metric_dataset_names(self):
        eval_results = {'v1': {'l2': [1.0, 0.5]}, 'v2': {'l2': [2.0, 1.5]}}
        ax = lgb.plot_metric(eval_results, dataset_names=['v2'])
        self.assertEqual(len(ax.get_lines()), 1)
        self.assertEqual(ax.get_lines()[0].get_label(), 'v2')
        self.assertRaises(ValueError, lgb.plot_metric, eval_results, dataset_names=[])
        self.assertRaises(ValueError, lgb.plot_metric, eval_results, dataset_names='v1')

    @unittest.skipIf(not matplotlib_installed, 'matplotlib not installed')
    def test_plot_metric_empty_eval_results_raises(self):
        self.assertRaises(ValueError, lgb.plot_metric, {})
