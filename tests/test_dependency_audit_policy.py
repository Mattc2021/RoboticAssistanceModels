from datetime import date
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location('audit_policy', Path(__file__).resolve().parents[1] / 'scripts/audit_dependencies.py')
p = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(p)
TODAY = date(2026, 12, 11)
ADVISORY = 'PYSEC-2026-139'
PINS = {'torch': '2.10.0+cu128', 'filelock': '4.3.0'}


def entry(**updates):
    result = dict(id=ADVISORY, package='torch', version=PINS['torch'], status='accepted',
                  reason='synthetic reason', mitigation='synthetic control', owner='maintainer',
                  reviewed_on='2026-12-10', expires='2027-03-01',
                  reference='https://osv.dev/vulnerability/' + ADVISORY, decision='synthetic decision')
    result.update(updates)
    return result


def exceptions(*rows):
    return p.load_exceptions({'schema_version': 1, 'exceptions': list(rows)}, TODAY)


def report(*ids):
    return {'dependencies': [{'name':'torch', 'version':'2.10.0', 'vulns':[{'id':i} for i in ids]},
                             {'name':'filelock', 'version':'4.3.0', 'vulns':[]}], 'fixes': []}


def test_exact_accepted_finding_passes_but_remains_visible():
    r = p.evaluate(report(ADVISORY), PINS, exceptions(entry()), TODAY, 1)
    assert r['passed'] and r['accepted'] == 1 and len(r['findings']) == 1


def test_new_finding_fails():
    r = p.evaluate(report(ADVISORY, 'PYSEC-2026-999'), PINS, exceptions(entry()), TODAY, 1)
    assert not r['passed'] and r['blocking'] == 1


def test_pending_fails():
    r = p.evaluate(report(ADVISORY), PINS, exceptions(entry(status='pending', reviewed_on=None, decision=None)), TODAY, 1)
    assert not r['passed'] and r['findings'][0]['status'] == 'pending'


def test_expiry_is_exclusive():
    r = p.evaluate(report(ADVISORY), PINS, exceptions(entry(expires=TODAY.isoformat())), TODAY, 1)
    assert not r['passed'] and r['findings'][0]['status'] == 'expired'


def test_expired_unused_acceptance_fails():
    assert not p.evaluate(report(), PINS, exceptions(entry(expires=TODAY.isoformat())), TODAY, 0)['passed']


@pytest.mark.parametrize('change', [{'version':'2.10.0'}, {'version':'2.9.0+cu128'}, {'package':'other'}])
def test_wrong_scope_fails(change):
    assert not p.evaluate(report(ADVISORY), PINS, exceptions(entry(**change)), TODAY, 1)['passed']


def test_clean_full_report_passes():
    assert p.evaluate(report(), PINS, exceptions(), TODAY, 0)['passed']


@pytest.mark.parametrize('bad', [None, {}, {'dependencies':[]}, {'dependencies':[{'name':'torch','skip_reason':'network'}]}, {'dependencies':[{'name':'torch','version':'2.10.0','vulns':[]}]}])
def test_incomplete_report_fails_closed(bad):
    with pytest.raises(ValueError):
        p.evaluate(bad, PINS, exceptions(), TODAY, 0)


@pytest.mark.parametrize('exit_code', [0, 2, -1])
def test_scanner_failure_or_inconsistent_exit_fails(exit_code):
    with pytest.raises(ValueError):
        p.evaluate(report(ADVISORY), PINS, exceptions(entry()), TODAY, exit_code)


def test_duplicate_and_version_mismatch_rejected():
    r = report()
    r['dependencies'].append(r['dependencies'][0])
    with pytest.raises(ValueError):
        p.evaluate(r, PINS, exceptions(), TODAY, 0)
    r = report()
    r['dependencies'][0]['version'] = '2.11.0'
    with pytest.raises(ValueError):
        p.evaluate(r, PINS, exceptions(), TODAY, 0)


@pytest.mark.parametrize('change', [{'id':'*'}, {'status':'ignored'}, {'decision':None}, {'reviewed_on':'2026-12-12'}, {'expires':'2027-12-11'}, {'reference':'https://example.invalid/'}])
def test_invalid_acceptance_rejected(change):
    with pytest.raises(ValueError):
        exceptions(entry(**change))


def test_duplicate_policy_rejected():
    with pytest.raises(ValueError):
        exceptions(entry(), entry())


@pytest.mark.parametrize('lock', ['', 'foo>=1', 'foo==1\nFOO==2', 'foo @ https://example.invalid/'])
def test_invalid_lock_rejected(lock):
    with pytest.raises(ValueError):
        p.parse_lock(lock)


def test_cuda_and_package_normalization():
    pins = p.parse_lock('Torch==2.10.0+cu128\njupyter_core==5.9.1\n')
    assert pins == {'torch':'2.10.0+cu128','jupyter-core':'5.9.1'}
    assert p.audit_versions(pins)['torch'] == '2.10.0'


def test_repository_register_has_valid_schema():
    path = Path(__file__).resolve().parents[1] / 'security/vulnerability-exceptions.json'
    # The register is intentionally editable as risks are reviewed or fixed.
    p.load_exceptions(json.loads(path.read_text()), date.today())
