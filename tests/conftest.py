import os
import tempfile

# Keep OpenMDAO's per-problem output folders (*_out/) out of the project tree.
os.environ.setdefault("OPENMDAO_WORKDIR", os.path.join(tempfile.gettempdir(), "openmdao_out"))
os.environ.setdefault("OPENMDAO_REPORTS", "0")   # no HTML reports
