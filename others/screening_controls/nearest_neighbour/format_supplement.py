"""Export six result columns per metric and retain full-precision contrasts and fold values."""
import csv
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

RESULTS = Path(__file__).resolve().parent / "reproduced/results"
DEST = RESULTS / "supplement_main_table.xlsx"
SCOPES = ("Pooled", "Per-kinase mean", "Per-kinase median")
METRICS = (("EF1", "EF1%", 2), ("AUROC", "AUROC", 4))
SD_NOTE = "Full KinSPEC cells show the estimate (fold SD). SD is the sample standard deviation across five folds (n = 5, ddof = 1)."
MEDIAN_NOTE = ("The per-kinase median estimate is the median of each kinase’s five-fold mean. Its fold SD is calculated "
               "from the five within-fold medians across kinases. The Fold values sheet lists these five medians.")
NOTES = [
    SD_NOTE, MEDIAN_NOTE,
    "For pooled results, SD uses the five pooled metrics. For the per-kinase mean, SD uses the five within-fold means across kinases, with equal weight for each eligible kinase.",
    "NN uses one fixed library of all known active molecules in the 10–50% band and contributes one value per candidate set. KinSPEC uses the five original model predictions.",
    "EF1% uses k = max(1, floor(N / 100)) pairs. Both methods rank in descending score order and retain the original test-row order within ties. VSDS-VD lists actives first within each kinase and the KIBA LUDe panels append decoys after measured pairs.",
]
DETAILS = [
    ("test_condition", "Test condition"), ("aggregation", "Aggregation"),
    ("n_pairs_per_fold", "Pairs"), ("n_actives_per_fold", "Actives"),
    ("n_kinases_AUROC", "AUROC kinases"), ("n_kinases_EF1", "EF1% kinases"),
    ("NN_AUROC", "NN AUROC"), ("KinSPEC_AUROC", "KinSPEC AUROC"),
    ("KinSPEC_AUROC_fold_SD", "AUROC fold SD"), ("KinSPEC_minus_NN_AUROC", "AUROC difference"),
    ("NN_EF1", "NN EF1%"), ("KinSPEC_EF1", "KinSPEC EF1%"),
    ("KinSPEC_EF1_fold_SD", "EF1% fold SD"), ("KinSPEC_minus_NN_EF1", "EF1% difference"),
]


def read_csv(name):
    with (RESULTS / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def header(cell, dark=False):
    cell.fill = PatternFill("solid", fgColor="25536A" if dark else "E0EBEF")
    cell.font = Font(name="Calibri", bold=True, color="FFFFFF" if dark else "18374A")
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def set_widths(sheet, widths):
    for j, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(j)].width = width


def add_metric_sheet(wb, metric, title, places, panels):
    ws = wb.create_sheet(title)
    ws.merge_cells("A1:G1")
    ws["A1"] = f"{title} on the 10–50% band"
    ws["A1"].font = Font(name="Calibri", bold=True, color="18374A", size=16)
    ws.row_dimensions[1].height = 28
    ws.freeze_panes = "B5"
    ws.sheet_view.showGridLines = False
    ws["A4"] = "Test condition"
    header(ws["A4"])
    csv_header = ["Test condition"]
    for i, scope in enumerate(SCOPES):
        col = 2 + 2*i
        ws.merge_cells(start_row=3, start_column=col, end_row=3, end_column=col+1)
        header(ws.cell(3, col, scope), dark=True)
        header(ws.cell(4, col, "NN"))
        header(ws.cell(4, col+1, "Full KinSPEC (fold SD)"))
        csv_header.extend([scope+" NN", scope+" full KinSPEC (fold SD)"])
    ws.row_dimensions[3].height = 22
    ws.row_dimensions[4].height = 24
    csv_rows = [csv_header]
    for i, (condition_name, rows) in enumerate(panels.items(), 5):
        ws.cell(i, 1, condition_name)
        display = [condition_name]
        for j, scope in enumerate(SCOPES):
            row = rows[scope]
            nn = float(row[f"NN_{metric}"])
            estimate = float(row[f"KinSPEC_{metric}"])
            sd = float(row[f"KinSPEC_{metric}_fold_SD"])
            cell_text = f"{estimate:.{places}f} ({sd:.{places}f})"
            cell = ws.cell(i, 2+2*j, nn)
            cell.number_format = "0."+"0"*places
            ws.cell(i, 3+2*j, cell_text).alignment = Alignment(horizontal="right", vertical="center")
            display.extend([f"{nn:.{places}f}", cell_text])
        csv_rows.append(display)
        ws.row_dimensions[i].height = 21
        for cell in ws[i]:
            cell.border = Border(bottom=Side(style="hair", color="CCD9DF"))
    out = RESULTS / f"supplement_{metric.lower()}_six_columns.csv"
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)
    tmp.replace(out)
    for i, note in enumerate(NOTES, 11):
        ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=7)
        cell = ws.cell(i, 1, note)
        cell.font = Font(name="Calibri", size=10, color="344C59")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.row_dimensions[i].height = 30
    set_widths(ws, [25, 12, 24, 12, 24, 12, 24])
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.fitToWidth = ws.page_setup.fitToHeight = 1
    ws.print_area = f"A1:G{ws.max_row}"


def numeric_sheet(wb, title, headers, values, widths):
    ws = wb.create_sheet(title)
    ws.append(headers)
    for cell in ws[1]:
        header(cell, dark=True)
    for data in values:
        ws.append(data)
    set_widths(ws, widths)
    ws.row_dimensions[1].height = 28
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    return ws


def main():
    rows = read_csv("supplement_main_table.csv")
    names = {row["condition"]: row["test_condition"] for row in rows}
    panels = {}
    for row in rows:
        panels.setdefault(row["test_condition"], {})[row["aggregation"]] = row
    if len(rows) != 15 or len(panels) != 5 or any(set(panel) != set(SCOPES) for panel in panels.values()):
        raise ValueError("Expected all five conditions and three aggregations")
    folds = read_csv("kinspec_fold_aggregates.csv")
    if len(folds) != 75:
        raise ValueError("Expected five fold-level values for each of the 15 comparisons")
    wb = Workbook()
    wb.remove(wb.active)
    for metric, title, places in METRICS:
        add_metric_sheet(wb, metric, title, places, panels)
    precise = []
    for row in rows:
        values = [row["test_condition"], row["aggregation"]]
        values.extend(int(row[key]) for key, _ in DETAILS[2:6])
        values.extend(float(row[key]) for key, _ in DETAILS[6:])
        precise.append(values)
    ws = numeric_sheet(wb, "Estimates and differences", [label for _, label in DETAILS], precise,
                       [25,21,14,12,14,14,15,18,17,19,13,17,15,17])
    for i, row in enumerate(precise, 2):
        for j in range(7, len(row)+1):
            ws.cell(i,j).number_format = "0.000000"
    fold_values = [[names[r["condition"]], r["aggregation"], int(r["fold"]),
                    float(r["KinSPEC_AUROC"]), float(r["KinSPEC_EF1"])] for r in folds]
    numeric_sheet(wb, "Fold values", ["Test condition","Aggregation","Fold","KinSPEC AUROC","KinSPEC EF1%"],
                  fold_values, [25,21,9,20,20])
    tmp = DEST.with_name("supplement_main_table.tmp.xlsx")
    wb.save(tmp)
    check = load_workbook(tmp, read_only=True, data_only=True)
    try:
        for metric, title, places in METRICS:
            exported = list(check[title].values)[4:9]
            for cells, (name, groups) in zip(exported, panels.items(), strict=True):
                expected = [name]
                for scope in SCOPES:
                    row = groups[scope]
                    expected.extend([float(row[f"NN_{metric}"]),
                                     f"{float(row[f'KinSPEC_{metric}']):.{places}f} "
                                     f"({float(row[f'KinSPEC_{metric}_fold_SD']):.{places}f})"])
                for actual, value in zip(cells, expected, strict=True):
                    matches = abs(actual - value) <= 1e-12 if isinstance(value, float) else actual == value
                    if not matches:
                        raise ValueError(f"Workbook discrepancy in {title} for {name}")
    finally:
        check.close()
    tmp.replace(DEST)
    print(f"Saved EF1% and AUROC with six result columns each, 15 full-precision comparisons and 75 fold summaries: {DEST}")


if __name__ == "__main__":
    main()
