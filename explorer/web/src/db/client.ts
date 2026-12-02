/**
 * The read-only SQLite connection.
 *
 * The database is built offline by explorer/loader/load.py and never written to
 * by the app, so the handle is opened `readonly` and `fileMustExist`: a missing
 * database is a clear error at the first query rather than an empty one that
 * silently returns no rows.
 */
import path from "node:path";

import Database from "better-sqlite3";
import { drizzle } from "drizzle-orm/better-sqlite3";

import * as schema from "./schema";

/** Default is explorer/data/adni.db, relative to explorer/web (the Next cwd). */
export const DB_PATH =
  process.env.ADNI_DB ?? path.join(process.cwd(), "..", "data", "adni.db");

export class DatabaseMissingError extends Error {
  constructor(
    readonly dbPath: string,
    options?: { cause?: unknown },
  ) {
    super(
      `No database at ${dbPath}. Build it with:\n` +
        `  python explorer/loader/load.py\n` +
        `It is gitignored by design (explorer/CLAUDE.md), so a fresh clone has none.`,
      options,
    );
    this.name = "DatabaseMissingError";
  }
}

let cached: ReturnType<typeof drizzle<typeof schema>> | undefined;

export function getDb() {
  if (!cached) {
    let sqlite: Database.Database;
    try {
      sqlite = new Database(DB_PATH, { readonly: true, fileMustExist: true });
    } catch (cause) {
      throw new DatabaseMissingError(DB_PATH, { cause });
    }
    // Reads only; no busy writers to wait for.
    sqlite.pragma("query_only = true");
    cached = drizzle(sqlite, { schema });
  }
  return cached;
}

export { schema };
