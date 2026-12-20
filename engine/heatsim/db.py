"""SQLite persistence for projects and drone surveys. Large files live on disk under DATA, never in rows.

Configuration (environment):
  HEATSIM_DATA            data directory (default: engine/data)
  HEATSIM_MAX_IMAGE_MB    largest accepted image (default 80)
  HEATSIM_MAX_IMAGES      images per survey (default 1500)
  HEATSIM_SURVEY_QUOTA_GB disk per survey (default 15)
  HEATSIM_MIN_FREE_GB     uploads are refused below this much free disk (default 5)
"""
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DATA = Path(os.environ.get('HEATSIM_DATA', Path(__file__).resolve().parents[1] / 'data'))
LIMITS = {
    'maxImageBytes': int(float(os.environ.get('HEATSIM_MAX_IMAGE_MB', 80)) * 2**20),
    'maxImages': int(os.environ.get('HEATSIM_MAX_IMAGES', 1500)),
    'surveyQuotaBytes': int(float(os.environ.get('HEATSIM_SURVEY_QUOTA_GB', 15)) * 2**30),
    'minFreeBytes': int(float(os.environ.get('HEATSIM_MIN_FREE_GB', 5)) * 2**30),
}

# Dashboard stages A–I. Status values: not_started, running, needs_attention, failed, completed.
STAGES = ['setup', 'upload', 'validation', 'reconstruction', 'rasters', 'review', 'preprocess', 'simulation', 'export']

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS surveys (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  name TEXT NOT NULL,
  survey_date TEXT, survey_time TEXT, notes TEXT,
  positioning TEXT NOT NULL DEFAULT 'unknown',   -- gps | rtk | ppk | unknown (as declared by the user)
  target_crs TEXT NOT NULL DEFAULT 'auto',       -- 'auto' (UTM zone from GPS) or 'EPSG:xxxx'
  stages TEXT NOT NULL,                          -- JSON {stage: status}
  validation TEXT,                               -- JSON report of the last validation
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS images (
  id TEXT PRIMARY KEY,
  survey_id TEXT NOT NULL REFERENCES surveys(id) ON DELETE CASCADE,
  filename TEXT NOT NULL, sha256 TEXT NOT NULL, bytes INTEGER NOT NULL,
  format TEXT, width INTEGER, height INTEGER,
  meta TEXT NOT NULL,                            -- JSON: camera, time, GPS, DJI XMP, quality metrics
  issues TEXT NOT NULL,                          -- JSON list of {level, code, message}
  created_at TEXT NOT NULL,
  UNIQUE (survey_id, filename)
);
CREATE TABLE IF NOT EXISTS aux_files (
  id TEXT PRIMARY KEY,
  survey_id TEXT NOT NULL REFERENCES surveys(id) ON DELETE CASCADE,
  kind TEXT NOT NULL,                            -- gcp | geo | calibration | flightlog | boundary | cad | ortho | other
  filename TEXT NOT NULL, bytes INTEGER NOT NULL,
  info TEXT NOT NULL,                            -- JSON parse result / issues
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS images_survey ON images(survey_id);
"""


@contextmanager
def connect():
    DATA.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DATA / 'heatsim.db', timeout=30)
    c.row_factory = sqlite3.Row
    c.execute('PRAGMA foreign_keys = ON')
    c.execute('PRAGMA journal_mode = ' + ('WAL' if os.environ.get('HEATSIM_SQLITE_WAL', '1') != '0' else 'DELETE'))  # 0 on a network share
    try:
        yield c
        c.commit()
    finally:
        c.close()


def survey_dir(sid: str) -> Path:
    if not sid.isalnum():  # ids are hex; never let a request build a path
        raise ValueError('bad survey id')
    return DATA / 'surveys' / sid


def approved_dir(sid: str) -> Path:
    """Folder of a flight's approved model (flights processed before WebODM)."""
    with connect() as c:
        r = c.execute('SELECT approved_job FROM surveys WHERE id = ?', (sid,)).fetchone()
    if not r or not r['approved_job']:
        raise ValueError('This survey has no approved model.')
    return survey_dir(sid) / 'outputs' / r['approved_job']
