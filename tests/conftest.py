"""Point the tests at a throwaway data folder, so they never touch real sessions."""
import os
import tempfile

os.environ["ATTENTION_DATA_DIR"] = tempfile.mkdtemp(prefix="attention-tests-")
