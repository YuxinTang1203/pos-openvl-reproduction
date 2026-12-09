"""Run the focused suite with this checkout's tests namespace, not installed tests."""
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2]
os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
sys.path.insert(0, str(ROOT / 'source/src'))
tests = types.ModuleType('tests')
tests.__path__ = [str(ROOT / 'source/tests')]
sys.modules['tests'] = tests
import pytest

raise SystemExit(pytest.main(['-c', str(ROOT/'source/pyproject.toml'), '-q', *[
    str(ROOT/'source/tests'/name) for name in (
        'test_generic_perception.py', 'test_visible_correspondence.py', 'test_active_perception.py', 'test_interaction_loop.py', 'test_interaction_recovery.py',
        'test_dinov2_part_grounding.py', 'test_phase_tools.py', 'test_v17_ablation.py',
    )], str(ROOT/'validation/transfer-study/test_study.py')]))
