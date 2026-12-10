import importlib
import unittest
from importlib.metadata import version


class DependencyImportTests(unittest.TestCase):
    def test_required_dependencies_import(self):
        dependencies = {
            "streamlit": "streamlit",
            "openai": "openai",
            "numpy": "numpy",
            "python-dotenv": "dotenv",
        }
        for distribution, module in dependencies.items():
            with self.subTest(dependency=distribution):
                importlib.import_module(module)
                print(f"{distribution}=={version(distribution)}")
