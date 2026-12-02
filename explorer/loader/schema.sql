PRAGMA journal_mode = WAL;

DROP TABLE IF EXISTS predictions;
DROP TABLE IF EXISTS routing;
DROP TABLE IF EXISTS roc_points;
DROP TABLE IF EXISTS calibration;
DROP TABLE IF EXISTS models;
DROP TABLE IF EXISTS experiments;

CREATE TABLE experiments (
  id          INTEGER PRIMARY KEY,
  slug        TEXT NOT NULL UNIQUE,
  method      TEXT NOT NULL CHECK (method IN ('baseline','corrected','calibrated')),
  train_split TEXT NOT NULL,
  seed        INTEGER NOT NULL,
  test_n      INTEGER,
  source_dir  TEXT NOT NULL
);

CREATE TABLE models (
  experiment_id  INTEGER NOT NULL REFERENCES experiments(id),
  name           TEXT NOT NULL,
  lam            REAL, n_features INTEGER, n_nonzero INTEGER,
  roc_auc        REAL, accuracy REAL, max_confidence REAL,
  auc_ci_lo      REAL, auc_ci_hi REAL, sensitivity REAL, specificity REAL,
  tp INTEGER, fp INTEGER, fn INTEGER, tn INTEGER,
  PRIMARY KEY (experiment_id, name)
);

CREATE TABLE predictions (
  experiment_id INTEGER NOT NULL REFERENCES experiments(id),
  rid           INTEGER NOT NULL,
  model         TEXT NOT NULL,
  gold          TEXT, y INTEGER,
  p_converter   REAL, confidence REAL,
  band          TEXT, pred TEXT, correct INTEGER,
  PRIMARY KEY (experiment_id, rid, model)
);

CREATE TABLE routing (
  experiment_id   INTEGER NOT NULL REFERENCES experiments(id),
  rid             INTEGER NOT NULL,
  hierarchy       TEXT NOT NULL CHECK (hierarchy IN ('modality','fusion')),
  gold            TEXT,
  decided_by      TEXT, decided_at_hop INTEGER,
  final_pred      TEXT, final_correct INTEGER,
  PRIMARY KEY (experiment_id, rid, hierarchy)
);

CREATE TABLE roc_points (
  experiment_id INTEGER NOT NULL REFERENCES experiments(id),
  model         TEXT NOT NULL,
  fpr REAL, tpr REAL, threshold REAL
);

CREATE TABLE calibration (
  experiment_id INTEGER NOT NULL REFERENCES experiments(id),
  model         TEXT NOT NULL,
  probabilities TEXT NOT NULL,
  platt_a REAL, platt_b REAL, brier REAL, log_loss REAL,
  calibration_slope REAL, calibration_intercept REAL,
  mean_p REAL, observed_rate REAL,
  PRIMARY KEY (experiment_id, model, probabilities)
);

CREATE INDEX idx_pred_exp_model ON predictions(experiment_id, model);
CREATE INDEX idx_pred_rid       ON predictions(rid);
CREATE INDEX idx_routing_rid    ON routing(rid);
CREATE INDEX idx_roc_exp_model  ON roc_points(experiment_id, model);
