"""Uploads are refused up front when the disk cannot hold them (instead of failing halfway with a half-written photo)."""
from collections import namedtuple

import pytest
from fastapi import HTTPException

from heatsim import analysis_api as api

DU = namedtuple('DU', 'total used free')
GB = 2 ** 30


def test_upload_refused_when_disk_too_full(tmp_path, monkeypatch):
    monkeypatch.setattr(api, 'UPLOADS', tmp_path / 'uploads')
    monkeypatch.setattr(api, 'RESERVE_BYTES', 2 * GB)
    monkeypatch.setattr(api.shutil, 'disk_usage', lambda p: DU(460 * GB, 457 * GB, 3 * GB))
    with pytest.raises(HTTPException) as e:
        api._need_space(int(2.5 * GB), 'these photos')            # 3 GB free < 2.5 GB + 2 GB reserve
    assert e.value.status_code == 507 and '3.0 GB free' in e.value.detail
    api._need_space(int(0.5 * GB), 'these photos')                # fits: no error


def test_unused_uploads_expire_but_never_needed_or_older_ones(tmp_path, monkeypatch):
    import json
    import os
    import time
    monkeypatch.setattr(api, 'UPLOADS', tmp_path / 'uploads')
    monkeypatch.setattr(api, 'ROOT', tmp_path / 'analyses')
    old = time.time() - 8 * 86400
    for name, mark in (('aaaaaaaaaaaa', True), ('bbbbbbbbbbbb', True), ('cccccccccccc', False), ('dddddddddddd', True)):
        d = api.UPLOADS / name
        d.mkdir(parents=True)
        (d / 'p1.JPG').write_bytes(b'x')
        if mark:
            (d / '.expires').write_text('7')
        if name != 'dddddddddddd':                                  # dddd: fresh, stays
            for p in d.iterdir():
                os.utime(p, (old, old))
    a = api.ROOT / 'site-1'
    a.mkdir(parents=True)
    (a / 'request.json').write_text(json.dumps({'job': 'j', 'request': {'photoUpload': 'bbbbbbbbbbbb'}}))  # still needed
    assert api.expire_uploads() == ['aaaaaaaaaaaa']
    assert sorted(p.name for p in api.UPLOADS.iterdir()) == ['bbbbbbbbbbbb', 'cccccccccccc', 'dddddddddddd']


def test_private_skips_filesystems_without_permissions(tmp_path, monkeypatch):
    from heatsim import fileio
    p = tmp_path / 'a.json'
    fileio.save_json(p, {'x': 1}, mode=0o600)
    assert (p.stat().st_mode & 0o777) == 0o600
    def refuse(*a, **k):
        raise PermissionError(1, 'Operation not permitted')  # what Azure Files answers
    monkeypatch.setattr(fileio.os, 'chmod', refuse)
    fileio.save_json(p, {'x': 2}, mode=0o600)                 # no crash on a share without permissions
    assert p.read_text() == '{"x": 2}'
