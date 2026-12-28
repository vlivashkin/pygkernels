import os
import stat
import tempfile
import unittest
from unittest import mock

import numpy as np

from pygkernels.cluster import KKMeans_kernlab


class TestKernlab(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.folder)

    def test_no_r(self):
        with mock.patch.dict(os.environ, {"PATH": self.folder}):
            with self.assertRaisesRegex(FileNotFoundError, "Rscript"):
                KKMeans_kernlab(2, device="cpu").predict(np.eye(4))
        self.assertEqual(os.listdir(), [])

    def test_result(self):
        """Rscript --vanilla kkmeans.r <kernel>.csv <n_clusters> writes labels to <kernel>.csv_result.csv"""
        os.mkdir("bin")
        with open("bin/Rscript", "w") as f:
            f.write('#!/bin/sh\nprintf \'"","x"\\n"1",1\\n"2",2\\n\' > "$3_result.csv"\n')
        os.chmod("bin/Rscript", stat.S_IRWXU)
        with mock.patch.dict(os.environ, {"PATH": f"{self.folder}/bin:{os.environ['PATH']}"}):
            self.assertEqual(KKMeans_kernlab(2, device="cpu").predict(np.eye(2)), [1, 2])
        self.assertEqual(os.listdir(), ["bin"])


if __name__ == "__main__":
    unittest.main()
