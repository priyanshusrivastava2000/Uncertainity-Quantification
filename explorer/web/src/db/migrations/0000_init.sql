CREATE TABLE `calibration` (
	`experiment_id` integer NOT NULL,
	`model` text NOT NULL,
	`probabilities` text NOT NULL,
	`platt_a` real,
	`platt_b` real,
	`brier` real,
	`log_loss` real,
	`calibration_slope` real,
	`calibration_intercept` real,
	`mean_p` real,
	`observed_rate` real,
	PRIMARY KEY(`experiment_id`, `model`, `probabilities`),
	FOREIGN KEY (`experiment_id`) REFERENCES `experiments`(`id`) ON UPDATE no action ON DELETE no action
);
--> statement-breakpoint
CREATE TABLE `experiments` (
	`id` integer PRIMARY KEY NOT NULL,
	`slug` text NOT NULL,
	`method` text NOT NULL,
	`train_split` text NOT NULL,
	`seed` integer NOT NULL,
	`test_n` integer,
	`source_dir` text NOT NULL,
	CONSTRAINT "experiments_method_check" CHECK("experiments"."method" IN ('baseline','corrected','calibrated'))
);
--> statement-breakpoint
CREATE UNIQUE INDEX `experiments_slug_unique` ON `experiments` (`slug`);--> statement-breakpoint
CREATE TABLE `models` (
	`experiment_id` integer NOT NULL,
	`name` text NOT NULL,
	`lam` real,
	`n_features` integer,
	`n_nonzero` integer,
	`roc_auc` real,
	`accuracy` real,
	`max_confidence` real,
	`auc_ci_lo` real,
	`auc_ci_hi` real,
	`sensitivity` real,
	`specificity` real,
	`tp` integer,
	`fp` integer,
	`fn` integer,
	`tn` integer,
	PRIMARY KEY(`experiment_id`, `name`),
	FOREIGN KEY (`experiment_id`) REFERENCES `experiments`(`id`) ON UPDATE no action ON DELETE no action
);
--> statement-breakpoint
CREATE TABLE `predictions` (
	`experiment_id` integer NOT NULL,
	`rid` integer NOT NULL,
	`model` text NOT NULL,
	`gold` text,
	`y` integer,
	`p_converter` real,
	`confidence` real,
	`band` text,
	`pred` text,
	`correct` integer,
	PRIMARY KEY(`experiment_id`, `rid`, `model`),
	FOREIGN KEY (`experiment_id`) REFERENCES `experiments`(`id`) ON UPDATE no action ON DELETE no action
);
--> statement-breakpoint
CREATE INDEX `idx_pred_exp_model` ON `predictions` (`experiment_id`,`model`);--> statement-breakpoint
CREATE INDEX `idx_pred_rid` ON `predictions` (`rid`);--> statement-breakpoint
CREATE TABLE `roc_points` (
	`experiment_id` integer NOT NULL,
	`model` text NOT NULL,
	`fpr` real,
	`tpr` real,
	`threshold` real,
	FOREIGN KEY (`experiment_id`) REFERENCES `experiments`(`id`) ON UPDATE no action ON DELETE no action
);
--> statement-breakpoint
CREATE INDEX `idx_roc_exp_model` ON `roc_points` (`experiment_id`,`model`);--> statement-breakpoint
CREATE TABLE `routing` (
	`experiment_id` integer NOT NULL,
	`rid` integer NOT NULL,
	`hierarchy` text NOT NULL,
	`gold` text,
	`decided_by` text,
	`decided_at_hop` integer,
	`final_pred` text,
	`final_correct` integer,
	PRIMARY KEY(`experiment_id`, `rid`, `hierarchy`),
	FOREIGN KEY (`experiment_id`) REFERENCES `experiments`(`id`) ON UPDATE no action ON DELETE no action,
	CONSTRAINT "routing_hierarchy_check" CHECK("routing"."hierarchy" IN ('modality','fusion'))
);
--> statement-breakpoint
CREATE INDEX `idx_routing_rid` ON `routing` (`rid`);