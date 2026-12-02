/**
 * The explorer's schema — and, per PLAN.md §9.2, the *only* schema artifact.
 *
 * `drizzle-kit generate` turns this file into src/db/migrations/*.sql, and the
 * Python loader applies that same generated SQL. There is deliberately no
 * second hand-written schema.sql to drift out of sync.
 */
import { relations, sql } from "drizzle-orm";
import {
  check,
  index,
  integer,
  primaryKey,
  real,
  sqliteTable,
  text,
} from "drizzle-orm/sqlite-core";

/** The 15 variants: method x train_split x seed (PLAN.md §3.2). */
export const experiments = sqliteTable(
  "experiments",
  {
    id: integer("id").primaryKey(),
    slug: text("slug").notNull().unique(),
    method: text("method", { enum: ["baseline", "corrected", "calibrated"] }).notNull(),
    trainSplit: text("train_split").notNull(),
    seed: integer("seed").notNull(),
    testN: integer("test_n"),
    sourceDir: text("source_dir").notNull(),
  },
  (t) => [
    check(
      "experiments_method_check",
      sql`${t.method} IN ('baseline','corrected','calibrated')`,
    ),
  ],
);

/** Five models per experiment, from model_results.csv + roc_summary.csv. */
export const models = sqliteTable(
  "models",
  {
    experimentId: integer("experiment_id")
      .notNull()
      .references(() => experiments.id),
    name: text("name").notNull(),
    lam: real("lam"),
    nFeatures: integer("n_features"),
    nNonzero: integer("n_nonzero"),
    rocAuc: real("roc_auc"),
    accuracy: real("accuracy"),
    maxConfidence: real("max_confidence"),
    aucCiLo: real("auc_ci_lo"),
    aucCiHi: real("auc_ci_hi"),
    sensitivity: real("sensitivity"),
    specificity: real("specificity"),
    tp: integer("tp"),
    fp: integer("fp"),
    fn: integer("fn"),
    tn: integer("tn"),
  },
  (t) => [primaryKey({ columns: [t.experimentId, t.name] })],
);

/** One row per (experiment, subject, model) — the unpivot of test_predictions.csv. */
export const predictions = sqliteTable(
  "predictions",
  {
    experimentId: integer("experiment_id")
      .notNull()
      .references(() => experiments.id),
    rid: integer("rid").notNull(),
    model: text("model").notNull(),
    gold: text("gold"),
    y: integer("y"),
    pConverter: real("p_converter"),
    confidence: real("confidence"),
    band: text("band"),
    pred: text("pred"),
    correct: integer("correct"),
  },
  (t) => [
    primaryKey({ columns: [t.experimentId, t.rid, t.model] }),
    index("idx_pred_exp_model").on(t.experimentId, t.model),
    index("idx_pred_rid").on(t.rid),
  ],
);

/** One row per (experiment, subject, hierarchy) — the unpivot of hierarchy_routing.csv. */
export const routing = sqliteTable(
  "routing",
  {
    experimentId: integer("experiment_id")
      .notNull()
      .references(() => experiments.id),
    rid: integer("rid").notNull(),
    hierarchy: text("hierarchy", { enum: ["modality", "fusion"] }).notNull(),
    gold: text("gold"),
    decidedBy: text("decided_by"),
    decidedAtHop: integer("decided_at_hop"),
    finalPred: text("final_pred"),
    finalCorrect: integer("final_correct"),
  },
  (t) => [
    primaryKey({ columns: [t.experimentId, t.rid, t.hierarchy] }),
    index("idx_routing_rid").on(t.rid),
    check("routing_hierarchy_check", sql`${t.hierarchy} IN ('modality','fusion')`),
  ],
);

/** ROC curve points, present for only some variants. */
export const rocPoints = sqliteTable(
  "roc_points",
  {
    experimentId: integer("experiment_id")
      .notNull()
      .references(() => experiments.id),
    model: text("model").notNull(),
    fpr: real("fpr"),
    tpr: real("tpr"),
    threshold: real("threshold"),
  },
  (t) => [index("idx_roc_exp_model").on(t.experimentId, t.model)],
);

/** Platt-scaling diagnostics, present for the six calibrated variants. */
export const calibration = sqliteTable(
  "calibration",
  {
    experimentId: integer("experiment_id")
      .notNull()
      .references(() => experiments.id),
    model: text("model").notNull(),
    probabilities: text("probabilities").notNull(),
    plattA: real("platt_a"),
    plattB: real("platt_b"),
    brier: real("brier"),
    logLoss: real("log_loss"),
    calibrationSlope: real("calibration_slope"),
    calibrationIntercept: real("calibration_intercept"),
    meanP: real("mean_p"),
    observedRate: real("observed_rate"),
  },
  (t) => [primaryKey({ columns: [t.experimentId, t.model, t.probabilities] })],
);

export const experimentsRelations = relations(experiments, ({ many }) => ({
  models: many(models),
  predictions: many(predictions),
  routing: many(routing),
  rocPoints: many(rocPoints),
  calibration: many(calibration),
}));

export const modelsRelations = relations(models, ({ one }) => ({
  experiment: one(experiments, {
    fields: [models.experimentId],
    references: [experiments.id],
  }),
}));

export type Experiment = typeof experiments.$inferSelect;
export type Model = typeof models.$inferSelect;
export type Prediction = typeof predictions.$inferSelect;
export type Routing = typeof routing.$inferSelect;
export type RocPoint = typeof rocPoints.$inferSelect;
export type Calibration = typeof calibration.$inferSelect;
