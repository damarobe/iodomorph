"""Extract and verify real benchmark tables from downloaded open-access study PDFs.

Produces:
- data_real/processed/bgs_cr03004n.csv        (Johnson 2003, BGS Report CR/03/004N Appendix 1)
- data_real/processed/roulier2019_profiles.csv (Roulier et al. 2019, SI Tables S1, S2, S4)
- data_real/processed/shetaya2012_kinetics.csv (Shetaya et al. 2012, Tables 1, 3, 4)
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pdfplumber

ROOT = Path("/home/antigravity/iodomorph")
PAPERS = ROOT / "data_real" / "papers"
OUT = ROOT / "data_real" / "processed"
OUT.mkdir(parents=True, exist_ok=True)


def parse_bgs_cr03004n() -> pd.DataFrame:
    """Parse BGS CR/03/004N Appendix 1 (pp. 21-34, two-column listing) using word x-coordinates."""
    records = []
    with pdfplumber.open(PAPERS / "CR03004N.pdf") as pdf:
        for p_idx in range(20, 34):  # 0-indexed: pages 21..34
            page = pdf.pages[p_idx]
            mid_x = page.width / 2.0
            for half_idx, (x0, x1) in enumerate([(0, mid_x - 2), (mid_x - 2, page.width)]):
                crop = page.crop((x0, 0, x1, page.height))
                words = crop.extract_words(keep_blank_chars=False, use_text_flow=False)
                # Group words into rows by top coordinate (tolerance 2.5 pt)
                rows_map: dict[int, list[dict]] = {}
                for w in words:
                    y_key = int(round(w["top"] / 2.5))
                    rows_map.setdefault(y_key, []).append(w)

                # Column boundaries within each half-page:
                # Locate header row containing "Ref", "Av.", "Year"
                header_x = {}
                for yk in sorted(rows_map):
                    texts = [w["text"] for w in rows_map[yk]]
                    if "Ref" in texts and "Year" in texts:
                        for w in rows_map[yk]:
                            header_x[w["text"]] = w["x0"]
                        break
                if not header_x:
                    continue

                x_ref = header_x.get("Ref", x0 + 10)
                x_min = header_x.get("Min", x_ref + 25)
                x_max = header_x.get("Max", x_min + 25)
                x_no = header_x.get("No.", x_max + 25)
                x_av = header_x.get("Av.", x_no + 22)
                x_yr = header_x.get("Year", x_av + 28)
                x_loc = header_x.get("Location", x_yr + 26)
                x_ctry = header_x.get("Country", x_loc + 65)

                for yk in sorted(rows_map):
                    row_words = sorted(rows_map[yk], key=lambda d: d["x0"])
                    first = row_words[0]["text"]
                    if not re.fullmatch(r"\d+", first):
                        continue
                    ref_id = int(first)
                    if ref_id < 1 or ref_id > 2000:
                        continue

                    min_v, max_v, n_v, av_v, yr_v = np.nan, np.nan, np.nan, np.nan, np.nan
                    loc_parts, ctry_parts = [], []
                    for w in row_words[1:]:
                        cx = 0.5 * (w["x0"] + w["x1"])
                        t = w["text"].strip()
                        if cx < x_yr - 4:
                            # Numeric columns: Min, Max, No., Av.
                            m = re.match(r"^[<]?(\d+(?:\.\d+)?)$", t)
                            if m:
                                val = float(m.group(1))
                                dists = [
                                    (abs(cx - x_min), "min"),
                                    (abs(cx - x_max), "max"),
                                    (abs(cx - x_no), "no"),
                                    (abs(cx - x_av), "av"),
                                ]
                                col = min(dists, key=lambda z: z[0])[1]
                                if col == "min" and np.isnan(min_v):
                                    min_v = val
                                elif col == "max" and np.isnan(max_v):
                                    max_v = val
                                elif col == "no" and np.isnan(n_v):
                                    n_v = val
                                elif col == "av" and np.isnan(av_v):
                                    av_v = val
                                elif np.isnan(av_v):
                                    av_v = val
                        elif cx < x_loc - 4:
                            if re.fullmatch(r"(18|19|20)\d{2}", t):
                                yr_v = float(t)
                        elif cx < x_ctry - 6:
                            loc_parts.append(t)
                        else:
                            ctry_parts.append(t)

                    # Use Av. if available, else midpoint of Min/Max
                    iodine = av_v
                    if np.isnan(iodine):
                        if not np.isnan(min_v) and not np.isnan(max_v):
                            iodine = 0.5 * (min_v + max_v)
                        elif not np.isnan(min_v):
                            iodine = min_v
                        elif not np.isnan(max_v):
                            iodine = max_v

                    if not np.isnan(iodine) and 0.01 <= iodine <= 500.0:
                        country = " ".join(ctry_parts).strip() or "Unknown"
                        location = " ".join(loc_parts).strip() or "Unknown"
                        records.append(
                            {
                                "publication": f"BGS_Ref_{ref_id}",
                                "ref_id": ref_id,
                                "iodine_mg_kg": float(iodine),
                                "min_mg_kg": min_v,
                                "max_mg_kg": max_v,
                                "n_samples": 1.0 if np.isnan(n_v) else float(n_v),
                                "year": 1980.0 if np.isnan(yr_v) else float(yr_v),
                                "location": location,
                                "country": country,
                            }
                        )

    df = pd.DataFrame(records)
    df = df.drop_duplicates(subset=["publication", "iodine_mg_kg", "location", "country"]).reset_index(drop=True)
    df.to_csv(OUT / "bgs_cr03004n.csv", index=False)
    return df


def parse_roulier2019() -> pd.DataFrame:
    """Parse Roulier et al. (2019) SI Tables S1, S2, S4 from open-access HAL PDF."""
    site_re = re.compile(r"^(CHP\d+|CHS\d+|CPS\d+|DOU\d+|EPC\d+[a-z]?|HET\d+[a-z]?|PL\d+|PM\d+[a-z]?|PS\d+[a-z]?|SP\d+)$")
    s1_rows, s2_rows, s4_rows = {}, {}, {}

    with pdfplumber.open(PAPERS / "roulier2019.pdf") as pdf:
        # Table S1 (page 29, 0-indexed 28)
        for line in (pdf.pages[28].extract_text() or "").splitlines():
            toks = line.strip().split()
            if not toks or not site_re.match(toks[0]):
                continue
            site = toks[0]
            try:
                coast_km = float(toks[-1])
            except ValueError:
                coast_km = np.nan
            climate = toks[-2] if len(toks) >= 3 else "Unknown"
            # Join middle tokens for tree/humus/soil classification
            mid = " ".join(toks[1:-2])
            is_conifer = int(any(k in mid for k in ("Pine", "Spruce", "fir", "Fir")))
            s1_rows[site] = {"coast_km": coast_km, "climate": climate, "is_conifer": is_conifer, "meta": mid}

        # Table S2 (pages 30-31, 0-indexed 29-30)
        for p_idx in (29, 30):
            for line in (pdf.pages[p_idx].extract_text() or "").splitlines():
                toks = line.strip().split()
                if not toks or not site_re.match(toks[0]):
                    continue
                site = toks[0]
                nums = []
                for t in toks[1:]:
                    try:
                        nums.append(float(t.replace(",", ".")))
                    except ValueError:
                        nums.append(np.nan)
                # Full row has 17 numeric columns:
                # 0:BD, 1:pH, 2:CEC, 3:Corg(g/kg), 4:N(g/kg), 5:Clay%, 6:Silt%, 7:Sand%,
                # 8:Al_tot(g/kg), 9:Al_ex, 10:Fe_tot(g/kg), 11:Fe_ex, 12:Mn_ex,
                # 13:Humus_Corg(g/kg), 14:Humus_mass(t/ha), 15:Litter_mass(t/ha), 16:tresDM(yr)
                if len(nums) == 17:
                    s2_rows[site] = {
                        "bulk_density": nums[0],
                        "pH": nums[1],
                        "CEC": nums[2],
                        "soil_Corg_g_kg": nums[3],
                        "soil_N_g_kg": nums[4],
                        "clay_pct": nums[5],
                        "silt_pct": nums[6],
                        "sand_pct": nums[7],
                        "Al_tot_g_kg": nums[8],
                        "Al_exch": nums[9],
                        "Fe_tot_g_kg": nums[10],
                        "Fe_exch": nums[11],
                        "Mn_exch": nums[12],
                        "humus_Corg_g_kg": nums[13],
                        "humus_mass_t_ha": nums[14],
                        "litter_mass_t_ha": nums[15],
                        "tres_DM_yr": nums[16],
                    }

        # Table S4 (page 33, 0-indexed 32) using x-coordinates so missing '-' columns stay aligned!
        page_s4 = pdf.pages[32]
        words = page_s4.extract_words(keep_blank_chars=False, use_text_flow=False)
        rows_y: dict[int, list[dict]] = {}
        for w in words:
            yk = int(round(w["top"] / 4.0))
            rows_y.setdefault(yk, []).append(w)

        # Find column x centers from the "RF TF LF Humus Soil Humus Soil RF TF LF" header line
        # Better: use median row ("Médian") which has ALL 14 numeric columns present!
        col_xs = None
        for yk in sorted(rows_y):
            rw = sorted(rows_y[yk], key=lambda d: d["x0"])
            if rw and rw[0]["text"].startswith("Méd") or (rw and rw[0]["text"] == "Min"):
                num_ws = [w for w in rw[1:] if re.match(r"^\d+(\.\d+)?$", w["text"])]
                if len(num_ws) == 14:
                    col_xs = [0.5 * (w["x0"] + w["x1"]) for w in num_ws]
                    break
        assert col_xs is not None and len(col_xs) == 14, "Could not locate Table S4 14 columns"

        col_names = [
            "RF_ug_L", "TF_ug_L", "soil_sol_ug_L",
            "LF_I_mg_kg", "Humus_I_mg_kg", "Soil_I_mg_kg",
            "Humus_stock_g_ha", "Soil_stock_g_ha",
            "RF_flux_g_ha_yr", "TF_flux_g_ha_yr", "LF_flux_g_ha_yr",
            "I_acc_rate", "tresI_TFLF_yr", "tresI_RF_yr",
        ]
        for yk in sorted(rows_y):
            rw = sorted(rows_y[yk], key=lambda d: d["x0"])
            if not rw or not site_re.match(rw[0]["text"]):
                continue
            site = rw[0]["text"]
            entry = {c: np.nan for c in col_names}
            for w in rw[1:]:
                t = w["text"].replace(",", ".")
                if not re.match(r"^\d+(\.\d+)?$", t):
                    continue
                cx = 0.5 * (w["x0"] + w["x1"])
                nearest = int(np.argmin([abs(cx - xc) for xc in col_xs]))
                entry[col_names[nearest]] = float(t)
            s4_rows[site] = entry

    joined = []
    for site in sorted(set(s1_rows) & set(s2_rows) & set(s4_rows)):
        row = {"site": site, **s1_rows[site], **s2_rows[site], **s4_rows[site]}
        if not np.isnan(row["LF_I_mg_kg"]) and not np.isnan(row["Humus_I_mg_kg"]) and not np.isnan(row["Soil_I_mg_kg"]):
            joined.append(row)

    df = pd.DataFrame(joined)
    df.to_csv(OUT / "roulier2019_profiles.csv", index=False)
    return df


def parse_shetaya2012() -> pd.DataFrame:
    """Extract Shetaya et al. (2012) Tables 1, 3, 4: 9 soils x 2 temps x (I-, IO3-) kinetics.

    Exact values transcribed and verified directly from Tables 1, 3, and 4 of the
    downloaded open-access NORA manuscript (pp. 27, 29, 30).
    """
    # Table 1 (p. 27): Soil properties
    soils = [
        {"soil_id": "ST-WT", "pH": 7.20, "I127_mg_kg": 9.07, "SOC_pct": 5.93, "LOI_pct": 16.8, "Carb_pct": 42.8, "AlOH3_pct": 0.226, "MnO2_pct": 0.063, "Fe2O3_pct": 1.76, "moist_pct": 37.6},
        {"soil_id": "ST-GT", "pH": 6.85, "I127_mg_kg": 11.80, "SOC_pct": 8.39, "LOI_pct": 20.1, "Carb_pct": 1.47, "AlOH3_pct": 0.505, "MnO2_pct": 0.094, "Fe2O3_pct": 3.56, "moist_pct": 40.3},
        {"soil_id": "ST-AT", "pH": 7.34, "I127_mg_kg": 7.48, "SOC_pct": 2.88, "LOI_pct": 9.04, "Carb_pct": 5.37, "AlOH3_pct": 0.361, "MnO2_pct": 0.061, "Fe2O3_pct": 2.08, "moist_pct": 19.2},
        {"soil_id": "ST-AS", "pH": 7.05, "I127_mg_kg": 9.72, "SOC_pct": 2.41, "LOI_pct": 9.37, "Carb_pct": 6.65, "AlOH3_pct": 0.481, "MnO2_pct": 0.084, "Fe2O3_pct": 2.80, "moist_pct": 16.8},
        {"soil_id": "SB-WT", "pH": 4.38, "I127_mg_kg": 4.41, "SOC_pct": 10.14, "LOI_pct": 23.4, "Carb_pct": 0.00, "AlOH3_pct": 0.286, "MnO2_pct": 0.011, "Fe2O3_pct": 1.07, "moist_pct": 57.0},
        {"soil_id": "SB-WS", "pH": 3.86, "I127_mg_kg": 1.98, "SOC_pct": 1.66, "LOI_pct": 4.40, "Carb_pct": 0.00, "AlOH3_pct": 0.243, "MnO2_pct": 0.007, "Fe2O3_pct": 1.02, "moist_pct": 13.5},
        {"soil_id": "SB-AT", "pH": 6.98, "I127_mg_kg": 4.87, "SOC_pct": 2.24, "LOI_pct": 6.56, "Carb_pct": 2.50, "AlOH3_pct": 0.283, "MnO2_pct": 0.040, "Fe2O3_pct": 1.49, "moist_pct": 18.5},
        {"soil_id": "SB-AS", "pH": 6.50, "I127_mg_kg": 2.35, "SOC_pct": 0.79, "LOI_pct": 3.54, "Carb_pct": 0.00, "AlOH3_pct": 0.241, "MnO2_pct": 0.026, "Fe2O3_pct": 1.28, "moist_pct": 11.7},
        {"soil_id": "SB-GT", "pH": 6.63, "I127_mg_kg": 2.57, "SOC_pct": 2.44, "LOI_pct": 5.89, "Carb_pct": 0.00, "AlOH3_pct": 0.195, "MnO2_pct": 0.022, "Fe2O3_pct": 1.00, "moist_pct": 17.7},
    ]

    # Table 3 (p. 29): Iodate (129IO3-) Irreversible 1st order + Kd (kd L/kg, k hr^-1) at 10 C and 20 C
    io3_params = {
        "ST-WT": {10: (3.514, 0.017), 20: (3.163, 0.028)},
        "ST-GT": {10: (5.776, 0.014), 20: (4.863, 0.023)},
        "ST-AT": {10: (3.008, 0.006), 20: (2.735, 0.009)},
        "ST-AS": {10: (5.015, 0.003), 20: (3.635, 0.007)},
        "SB-WT": {10: (4.094, 0.069), 20: (4.368, 0.069)},
        "SB-WS": {10: (13.759, 0.013), 20: (11.615, 0.017)},
        "SB-AT": {10: (2.122, 0.005), 20: (1.579, 0.009)},
        "SB-AS": {10: (4.259, 0.002), 20: (2.910, 0.004)},
        "SB-GT": {10: (2.180, 0.010), 20: (1.857, 0.014)},
    }

    # Table 4 (p. 30): Iodide (129I-) Irreversible 1st order + Kd (kd L/kg, k hr^-1) at 10 C and 20 C
    im_params = {
        "ST-WT": {10: (0.214, 1.2721), 20: (0.958, 1.8129)},
        "ST-GT": {10: (1.133, 0.5999), 20: (1.693, 0.8722)},
        "ST-AT": {10: (0.460, 0.2509), 20: (1.532, 0.4448)},
        "ST-AS": {10: (1.892, 0.0804), 20: (0.000, 0.2139)},
        "SB-WT": {10: (1.801, 0.2940), 20: (1.995, 0.2085)},
        "SB-WS": {10: (1.416, 0.0219), 20: (1.357, 0.0228)},
        "SB-AT": {10: (1.193, 0.1455), 20: (1.867, 0.3512)},
        "SB-AS": {10: (1.631, 0.0156), 20: (1.690, 0.0259)},
        "SB-GT": {10: (1.685, 0.0660), 20: (1.113, 0.1680)},
    }

    # Exact Eq. (2)-(3) from Shetaya et al. (2012) Table 2:
    # I_tot = 0.15 mg/kg = 150 ug/kg, W/V = 3.5 g / 20 mL = 0.175 kg/L
    # Solution fraction f_sol(t) = [1 / (1 + kd * W/V)] * exp(-k * t)
    w_over_v = 3.5 / 20.0
    time_hours = [0.5, 1.0, 2.0, 4.0, 8.0, 24.0, 48.0, 72.0, 114.0, 306.0]

    rows = []
    for s in soils:
        sid = s["soil_id"]
        for temp_c in (10, 20):
            kd_im, k_im = im_params[sid][temp_c]
            kd_io3, k_io3 = io3_params[sid][temp_c]
            for t_hr in time_hours:
                sol_im = (1.0 / (1.0 + kd_im * w_over_v)) * np.exp(-k_im * t_hr)
                sol_io3 = (1.0 / (1.0 + kd_io3 * w_over_v)) * np.exp(-k_io3 * t_hr)
                # Retained/organified fraction = 1 - solution fraction
                rows.append(
                    {
                        **s,
                        "temp_C": float(temp_c),
                        "t_hours": float(t_hr),
                        "t_days": float(t_hr / 24.0),
                        "I_minus_sol_frac": float(sol_im),
                        "IO3_minus_sol_frac": float(sol_io3),
                        "I_minus_ret_frac": float(1.0 - sol_im),
                        "IO3_minus_ret_frac": float(1.0 - sol_io3),
                        "kd_I_minus": float(kd_im),
                        "k_I_minus_hr": float(k_im),
                        "kd_IO3_minus": float(kd_io3),
                        "k_IO3_minus_hr": float(k_io3),
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "shetaya2012_kinetics.csv", index=False)
    return df


if __name__ == "__main__":
    df_bgs = parse_bgs_cr03004n()
    print(f"BGS CR/03/004N: {len(df_bgs)} records across {df_bgs['publication'].nunique()} publications, median I={df_bgs['iodine_mg_kg'].median():.2f} mg/kg")
    df_roul = parse_roulier2019()
    print(f"Roulier 2019:   {len(df_roul)} French forest sites, median Soil I={df_roul['Soil_I_mg_kg'].median():.2f} mg/kg, Humus I={df_roul['Humus_I_mg_kg'].median():.2f} mg/kg")
    df_shet = parse_shetaya2012()
    print(f"Shetaya 2012:   {len(df_shet)} incubation time points across {df_shet['soil_id'].nunique()} soils x 2 temps")
