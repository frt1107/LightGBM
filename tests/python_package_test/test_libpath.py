# coding: utf-8
# pylint: skip-file
import os
import unittest

from lightgbm.libpath import find_lib_path


class TestLibPath(unittest.TestCase):

    def setUp(self):
        self.build_doc = os.environ.get('LIGHTGBM_BUILD_DOC', None)

    def tearDown(self):
        if self.build_doc is None:
            os.environ.pop('LIGHTGBM_BUILD_DOC', None)
        else:
            os.environ['LIGHTGBM_BUILD_DOC'] = self.build_doc

    def test_library_is_found(self):
        lib_path = find_lib_path()
        self.assertGreater(len(lib_path), 0)
        for path in lib_path:
            self.assertTrue(os.path.isfile(path))
            self.assertTrue(os.path.isabs(path))
            self.assertTrue(os.path.basename(path).startswith('lib_lightgbm'))

    def test_no_library_needed_while_building_docs(self):
        os.environ['LIGHTGBM_BUILD_DOC'] = '1'
        self.assertEqual(find_lib_path(), [])

    def test_windows_paths_are_searched_on_windows(self):
        os.environ.pop('LIGHTGBM_BUILD_DOC', None)
        searched = []
        original_name, original_exists = os.name, os.path.exists

        def fake_exists(path):
            searched.append(path)
            return False

        os.name = 'nt'
        os.path.exists = fake_exists
        try:
            self.assertRaises(Exception, find_lib_path)
        finally:
            os.name = original_name
            os.path.exists = original_exists
        self.assertGreater(len(searched), 0)
        for path in searched:
            self.assertTrue(path.endswith('lib_lightgbm.dll'))

    def test_raises_when_library_is_missing(self):
        os.environ.pop('LIGHTGBM_BUILD_DOC', None)
        original_isfile = os.path.isfile
        os.path.isfile = lambda path: False
        try:
            self.assertRaises(Exception, find_lib_path)
        finally:
            os.path.isfile = original_isfile
