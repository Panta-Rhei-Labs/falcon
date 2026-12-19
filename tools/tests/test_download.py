import sys
import unittest
from unittest.mock import patch

import download


class Download(unittest.TestCase):
    def test_pins_both_model_urls_and_checksums(self):
        with (
            patch.object(download, "fetch") as fetch,
            patch.object(sys, "argv", ["download.py"]),
        ):
            download.main()
        self.assertEqual(fetch.call_count, 2)
        for call in fetch.call_args_list:
            _, url, files = call.args
            self.assertRegex(url, r"/resolve/[a-f0-9]{40}$")
            self.assertRegex(files["model.safetensors"], r"^[0-9a-f]{64}$")
