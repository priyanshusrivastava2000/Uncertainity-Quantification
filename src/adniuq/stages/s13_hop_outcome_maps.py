from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..figures import plot_hop_outcome_map
from ..io import write_csv
from ..paths import (
    FUSION_HANDOFF_DIR,
    FUSION_PREDICTIONS_CSV,
    HANDOFF_DIR,
    HANDOFF_PREDICTIONS_CSV,
    HOP_MAPS_DIR,
    require,
)
from .s10_modality_handoff import name

# stages 10 and 11 say how many patients each model keeps and how many it hands on. This
# opens up the kept ones: at every hop, of the patients the model was confident about,
# how many were right and how many wrong, and of each, how many were stable and how many
# converted. Nothing is re-fitted - it reads the test-half predictions those stages wrote
# and replays the same routing: a model keeps a patient at confidence >= the gate and
# hands the rest to the next model in the chain.

HIERARCHIES = {
    "modality": {
        "chain": ["mmse", "mri", "csf"],
        "predictions": HANDOFF_PREDICTIONS_CSV,
        "dir": HANDOFF_DIR,
    },
    "fusion": {
        "chain": ["mmse", "mmse_mri", "mmse_mri_csf"],
        "predictions": FUSION_PREDICTIONS_CSV,
        "dir": FUSION_HANDOFF_DIR,
    },
}

# the reference both chains are measured against: the CSF model on its own, scoring every
# test patient with no earlier model filtering them. Stage 10 already scored the whole
# test half with it, so its column of the hand-off predictions is all that is needed.
STANDALONE = {"model": "csf", "predictions": HANDOFF_PREDICTIONS_CSV}

ROWS = ("confident, correct", "confident, incorrect", "handed on")
# the handed-on patients still get a call from the model that passed them on; these split
# it the same way. They sit alongside "handed on" in the counts, and the heatmap leaves
# them out.
UNSURE_ROWS = ("underconfident, correct", "underconfident, incorrect")
COLS = ("stable", "converter")


def hop_counts(preds: pd.DataFrame, chain: list, gate: float) -> pd.DataFrame:
    """One row per hop x outcome group x true label, following the hand-off."""
    converter = preds["y"].to_numpy() == 1
    incoming = np.ones(len(preds), dtype=bool)
    rows = []
    for hop, model in enumerate(chain, start=1):
        confident = preds[f"{model}_confidence"].to_numpy() >= gate
        correct = preds[f"{model}_correct"].to_numpy() == 1
        kept = incoming & confident
        groups = {
            ROWS[0]: kept & correct,
            ROWS[1]: kept & ~correct,
            ROWS[2]: incoming & ~confident,
            UNSURE_ROWS[0]: incoming & ~confident & correct,
            UNSURE_ROWS[1]: incoming & ~confident & ~correct,
        }
        for group, mask in groups.items():
            for label, label_mask in (("stable", ~converter), ("converter", converter)):
                cell = mask & label_mask
                rows.append({
                    "hop": hop,
                    "model": name(model),
                    "group": group,
                    "gold": label,
                    "n": int(cell.sum()),
                    "incoming_n": int(incoming.sum()),
                    "incoming_label_n": int((incoming & label_mask).sum()),
                    "confident_n": int(kept.sum()),
                    "pct_of_confident": (round(100.0 * cell.sum() / kept.sum(), 1)
                                         if group in ROWS[:2] and kept.any()
                                         else np.nan),
                    "pct_of_incoming_label": (
                        round(100.0 * cell.sum() / (incoming & label_mask).sum(), 1)
                        if (incoming & label_mask).any() else np.nan),
                })
        incoming = incoming & ~confident
    return pd.DataFrame(rows)


def count(block: pd.DataFrame, group: str, gold: str) -> int:
    return int(block.loc[(block["group"] == group) & (block["gold"] == gold), "n"].iloc[0])


def workbook_formats(wb) -> dict:
    """The cell styles every count workbook shares."""
    base = {"font_name": "Arial", "font_size": 10, "valign": "vcenter"}
    return {
        "title": wb.add_format({**base, "bold": True, "font_size": 12}),
        "note": wb.add_format({**base, "italic": True, "font_color": "#6b6b6b"}),
        "group": wb.add_format({**base, "bold": True, "align": "center", "border": 1,
                                "bg_color": "#d9d9d9", "text_wrap": True}),
        "head": wb.add_format({**base, "bold": True, "align": "center", "border": 1,
                               "bg_color": "#f2f2f2", "text_wrap": True}),
        "text": wb.add_format({**base, "border": 1}),
        # blue = a count read from the predictions, black = a formula
        "input": wb.add_format({**base, "border": 1, "align": "center",
                                "font_color": "#0000ff"}),
        "calc": wb.add_format({**base, "border": 1, "align": "center"}),
        "total": wb.add_format({**base, "border": 1, "align": "center", "bold": True}),
        "check": wb.add_format({**base, "border": 1, "align": "center",
                                "font_color": "#6b6b6b"}),
        "metric": wb.add_format({**base, "border": 1, "align": "center",
                                 "num_format": "0.000"}),
        "wrap": wb.add_format({**base, "text_wrap": True}),
    }


def write_hop_sheet(wb, fmt, sheet_name, chain_label, counts, note, gate) -> None:
    """One row per hop: arrived / confident / underconfident, each split stable /
    converter, and each of confident and underconfident split again into correct /
    incorrect. The counted cells are those four correct/incorrect blocks; every total,
    the confident and underconfident sums and the arrivals are formulas over them, so
    the sheet stays consistent if a count is edited."""
    from xlsxwriter.utility import xl_rowcol_to_cell as cell

    # (group header, [sub-headers]) - columns from C onwards
    groups = [
        ("Arrived at hop", ["Stable", "Converter", "Total"]),
        (f"Confident (conf >= {gate:.2f})", ["Stable", "Converter", "Total"]),
        (f"Underconfident (conf < {gate:.2f})", ["Stable", "Converter", "Total"]),
        ("Confident & correct", ["Stable", "Converter", "Total"]),
        ("Confident & incorrect", ["Stable", "Converter", "Total"]),
        ("Underconfident & correct", ["Stable", "Converter", "Total"]),
        ("Underconfident & incorrect", ["Stable", "Converter", "Total"]),
        ("Check", ["Handed on = next hop's arrivals"]),
    ]
    col = {}
    c = 2
    for g, subs in groups:
        for s in subs:
            col[(g.split(" (")[0].split(",")[0], s)] = c
            c += 1
    ARR, CONF, UNDER = "Arrived at hop", "Confident", "Underconfident"
    COR, INC = "Confident & correct", "Confident & incorrect"
    UCOR, UINC = "Underconfident & correct", "Underconfident & incorrect"

    ws = wb.add_worksheet(sheet_name)
    ws.hide_gridlines(2)
    ws.write(0, 0, f"{sheet_name}: {chain_label}", fmt["title"])
    ws.write(1, 0, note, fmt["note"])

    top, sub = 3, 4
    ws.merge_range(top, 0, sub, 0, "Hop", fmt["head"])
    ws.merge_range(top, 1, sub, 1, "Model", fmt["head"])
    c = 2
    for g, subs in groups:
        if len(subs) > 1:
            ws.merge_range(top, c, top, c + len(subs) - 1, g, fmt["group"])
        else:
            ws.write(top, c, g, fmt["group"])
        for s in subs:
            ws.write(sub, c, s, fmt["head"])
            c += 1

    hops = sorted(counts["hop"].unique())
    first_row = sub + 1
    chk = col[("Check", "Handed on = next hop's arrivals")]
    for i, hop in enumerate(hops):
        r = first_row + i
        block = counts[counts["hop"] == hop]
        ws.write_number(r, 0, int(hop), fmt["calc"])
        ws.write(r, 1, block.iloc[0]["model"], fmt["text"])

        values = {}
        for g, row_group in ((COR, ROWS[0]), (INC, ROWS[1]),
                             (UCOR, UNSURE_ROWS[0]), (UINC, UNSURE_ROWS[1])):
            for s, gold in (("Stable", "stable"), ("Converter", "converter")):
                values[(g, s)] = count(block, row_group, gold)
                ws.write_number(r, col[(g, s)], values[(g, s)], fmt["input"])

        def ref(g, s):
            return cell(r, col[(g, s)])

        def formula(g, s, text, value, style="calc"):
            values[(g, s)] = value
            ws.write_formula(r, col[(g, s)], text, fmt[style], value)

        for s in ("Stable", "Converter"):
            formula(CONF, s, f"={ref(COR, s)}+{ref(INC, s)}",
                    values[(COR, s)] + values[(INC, s)])
            formula(UNDER, s, f"={ref(UCOR, s)}+{ref(UINC, s)}",
                    values[(UCOR, s)] + values[(UINC, s)])
            formula(ARR, s, f"={ref(CONF, s)}+{ref(UNDER, s)}",
                    values[(CONF, s)] + values[(UNDER, s)])
        for g in (ARR, CONF, UNDER, COR, INC, UCOR, UINC):
            formula(g, "Total", f"={ref(g, 'Stable')}+{ref(g, 'Converter')}",
                    values[(g, "Stable")] + values[(g, "Converter")], "total")

        if i + 1 < len(hops):
            nxt = counts[counts["hop"] == hops[i + 1]]
            ok = (values[(UNDER, "Total")] == int(nxt.iloc[0]["incoming_n"]))
            ws.write_formula(
                r, chk,
                f'=IF({ref(UNDER, "Total")}={cell(r + 1, col[(ARR, "Total")])},'
                f'"ok","MISMATCH")',
                fmt["check"], "ok" if ok else "MISMATCH")
        else:
            ws.write(r, chk, "last hop: still unsure" if len(hops) > 1
                     else "no next model", fmt["check"])

    ws.set_column(0, 0, 6)
    ws.set_column(1, 1, 16)
    ws.set_column(2, chk - 1, 10.5)
    ws.set_column(chk, chk, 22)
    ws.set_row(top, 28)
    ws.set_row(sub, 18)
    ws.freeze_panes(first_row, 2)
    ws.write(first_row + len(hops) + 1, 0,
             "Blue = counted from the test predictions; black = formula.", fmt["note"])


def write_workbook(tables: dict, gate: float, path: Path) -> Path:
    """One hop sheet per hierarchy (see write_hop_sheet), then the notes."""
    import xlsxwriter

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = xlsxwriter.Workbook(path)
    fmt = workbook_formats(wb)
    for sheet_name, (chain_label, counts, note) in tables.items():
        write_hop_sheet(wb, fmt, sheet_name, chain_label, counts, note, gate)

    notes = wb.add_worksheet("Notes")
    notes.hide_gridlines(2)
    notes.set_column(0, 0, 110)
    lines = [
        ("How to read these sheets", "title"),
        ("Source: outputs/10_modality_handoff/handoff_test_predictions.csv and "
         "outputs/11_fusion_handoff/fusion_test_predictions.csv (written by stages 10 "
         "and 11); nothing is re-fitted.", "text"),
        (f"Hop 1 sees every test patient. A model is confident about a patient when its "
         f"confidence (max of P(converter), 1-P(converter)) is >= {gate:.2f}; those "
         "patients are kept and get that model's call.", "text"),
        ("Underconfident patients are handed on, so they are exactly the patients who "
         "arrive at the next hop; the Check column confirms that.", "text"),
        ("Stable / Converter is the true outcome (the conversion label), not the "
         "model's prediction. Correct / incorrect compares the model's call with it.",
         "text"),
        ("Underconfident patients at the last hop were not confidently called by any "
         "model in the chain.", "text"),
        ("The CSF alone sheet is the CSF model on every test patient, with no earlier "
         "model filtering them: the same 388 patients and the same fitted CSF model as "
         "hop 3 of the modality hierarchy, which only sees the patients MMSE and MRI "
         "handed on.", "text"),
        ("The same counts are drawn as heatmaps in hop_outcome_map.png in "
         "10_modality_handoff and 11_fusion_handoff.", "text"),
    ]
    for i, (line, style) in enumerate(lines):
        notes.write(i, 0, line, fmt["title"] if style == "title" else fmt["wrap"])

    wb.close()
    return path


def main(argv: list | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="s13_hop_outcome_maps",
        description="At every hop of both hand-off chains, split the patients the model "
                    "was confident about into correct/incorrect x stable/converter.",
    )
    parser.add_argument("--gate", type=float, default=0.70,
                        help="confidence a model must reach to keep a patient")
    args = parser.parse_args(argv)

    tables = {}
    for key, spec in HIERARCHIES.items():
        require(spec["predictions"])
        preds = pd.read_csv(spec["predictions"])
        counts = hop_counts(preds, spec["chain"], args.gate)

        print("\n" + "=" * 92)
        print(f"{key.upper()} HIERARCHY  -  "
              + " -> ".join(name(m) for m in spec["chain"])
              + f"  (test half, n={len(preds)}, gate {args.gate:.2f})")
        print("=" * 92)
        for hop, block in counts.groupby("hop", sort=True):
            table = block.pivot(index="group", columns="gold", values="n")
            table = table.loc[list(ROWS), list(COLS)]
            first = block.iloc[0]
            print(f"\n  hop {hop}: {first['model']}  - {first['incoming_n']} arrive, "
                  f"{first['confident_n']} confident")
            print(table.to_string())

        out_csv = write_csv(counts, Path(spec["dir"]) / "hop_outcome_map.csv")
        out_png = Path(spec["dir"]) / "hop_outcome_map.png"
        plot_hop_outcome_map(counts, ROWS, COLS, out_png)
        print(f"\n  written: {out_csv}\n           {out_png}")
        tables[f"{key.capitalize()} hierarchy"] = (
            " -> ".join(name(m) for m in spec["chain"]), counts,
            f"Test half of the 50-50 split (n={len(preds)}). Each model keeps the "
            f"patients it scores at confidence >= {args.gate:.2f} and hands the rest to "
            "the next model.")

    # a one-model chain is the standalone model: every test patient arrives at hop 1
    require(STANDALONE["predictions"])
    preds = pd.read_csv(STANDALONE["predictions"])
    model = STANDALONE["model"]
    counts = hop_counts(preds, [model], args.gate)
    table = counts.pivot(index="group", columns="gold", values="n").loc[list(ROWS),
                                                                         list(COLS)]
    print("\n" + "=" * 92)
    print(f"{name(model)} ALONE  (test half, n={len(preds)}, gate {args.gate:.2f})")
    print("=" * 92)
    print(table.rename(index={ROWS[2]: "underconfident"}).to_string())
    tables[f"{name(model)} alone"] = (
        f"{name(model)} classifier on every test patient", counts,
        f"Test half of the 50-50 split (n={len(preds)}), scored by {name(model)} alone "
        f"with no hand-off. Confident = confidence >= {args.gate:.2f}.")

    xlsx = write_workbook(tables, args.gate, HOP_MAPS_DIR / "hop_outcome_counts.xlsx")
    print(f"\n  written: {xlsx}")


if __name__ == "__main__":
    main()
